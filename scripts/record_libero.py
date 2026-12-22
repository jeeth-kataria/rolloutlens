#!/usr/bin/env python3
"""Record LIBERO rollouts as RolloutTrace JSON files plus MP4 video.

Usage (dummy policy, local test):
    MUJOCO_GL=cgl python scripts/record_libero.py \
        --suite libero_spatial --episodes 2 --seed 42 --out-dir outputs/

Usage (SmolVLA on Kaggle):
    python scripts/record_libero.py \
        --policy HuggingFaceVLA/smolvla_libero \
        --suite libero_spatial --episodes 20 --seed 42 --out-dir outputs/

Writes per episode:
    {out_dir}/{suite}_t{task_id}_e{episode}.json   — RolloutTrace
    {out_dir}/{suite}_t{task_id}_e{episode}.mp4    — agentview video
    {out_dir}/config.json                          — reproducibility metadata

All APIs verified against lerobot 0.4.4, hf-libero 0.1.6, robosuite 1.4.0.
See notes/2026-12-22-libero-state.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# Max steps per suite (from lerobot/envs/libero.py lines 88-94)
SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

# Dummy no-op action (from lerobot/envs/libero.py line 81-82)
DUMMY_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Record LIBERO rollouts with privileged sim state + video.",
    )
    p.add_argument("--suite", default="libero_spatial",
                    help="LIBERO suite name (default: libero_spatial)")
    p.add_argument("--task-ids", type=int, nargs="*", default=None,
                    help="Task IDs to record (default: all tasks in suite)")
    p.add_argument("--episodes", type=int, default=2,
                    help="Episodes per task (default: 2)")
    p.add_argument("--seed", type=int, default=42,
                    help="Base random seed (default: 42)")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"),
                    help="Output directory (default: outputs/)")
    p.add_argument("--policy", type=str, default="",
                    help="Policy HF model ID. If empty, uses zero actions (dummy).")
    p.add_argument("--camera", default="agentview_image",
                    help="Camera for video (default: agentview_image)")
    p.add_argument("--video-fps", type=int, default=20,
                    help="Video FPS (default: 20, matches LIBERO control_freq)")
    p.add_argument("--img-height", type=int, default=256,
                    help="Observation image height (default: 256)")
    p.add_argument("--img-width", type=int, default=256,
                    help="Observation image width (default: 256)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------

def make_env(suite_name: str, task_id: int, img_h: int, img_w: int):
    """Create a LIBERO ControlEnv for one task.

    Uses OffScreenRenderEnv directly (not LiberoEnv) because:
    - LiberoEnv auto-resets on termination, losing the final frame
    - LiberoEnv strips privileged state from observations
    - We need the raw robosuite obs for state_fn and video frames

    Verified: env_wrapper.py OffScreenRenderEnv → ControlEnv (hf-libero 0.1.6)
    """
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()
    suite = bench[suite_name]()
    task = suite.get_task(task_id)

    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file,
    )
    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        camera_heights=img_h,
        camera_widths=img_w,
    )
    return env, suite, task


def load_init_states(suite, task_id: int) -> np.ndarray:
    """Load initial MuJoCo states for a task.

    Verified: lerobot/envs/libero.py get_task_init_states (lines 70-77)
    """
    import torch
    from libero.libero import get_libero_path

    init_states_path = (
        Path(get_libero_path("init_states"))
        / suite.tasks[task_id].problem_folder
        / suite.tasks[task_id].init_states_file
    )
    return torch.load(init_states_path, weights_only=False)


def reset_env(env, init_states, episode_idx: int, seed: int, num_wait: int = 10):
    """Reset the env to a specific init state and settle physics.

    Replicates the reset logic from LiberoEnv.reset()
    (lerobot/envs/libero.py lines 296-309).
    """
    env.seed(seed)
    env.reset()
    init_state = init_states[episode_idx % len(init_states)]
    raw_obs = env.set_init_state(init_state)

    # Settle physics with no-op steps (same as LiberoEnv, line 307-308)
    for _ in range(num_wait):
        raw_obs, _, _, _ = env.step(DUMMY_ACTION)

    return raw_obs


# ---------------------------------------------------------------------------
# Act functions
# ---------------------------------------------------------------------------

def make_dummy_act_fn():
    """Returns zero actions. For testing the pipeline without a policy."""
    def act_fn(_obs):
        return DUMMY_ACTION.copy()
    return act_fn


def load_policy(policy_path: str):
    """Load a HuggingFace policy and its processor pipelines.

    Returns (policy, libero_processor, preprocessor, postprocessor, device).
    Requires torch and lerobot (GPU recommended).

    All APIs verified against lerobot 0.4.4 source.
    """
    import torch
    from lerobot.policies.pretrained import PreTrainedPolicy
    from lerobot.processor.env_processor import LiberoProcessorStep

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading policy '%s' on %s", policy_path, device)

    policy = PreTrainedPolicy.from_pretrained(policy_path)
    policy.to(device)
    policy.eval()

    libero_processor = LiberoProcessorStep()

    # Build policy pre/post processors
    # Verified: lerobot_eval.py lines 537-549
    from lerobot.policies.factory import make_pre_post_processors
    preprocessor_overrides = {
        "rename_observations_processor": {"rename_map": {}},
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=policy_path,
        preprocessor_overrides=preprocessor_overrides,
    )

    return policy, libero_processor, preprocessor, postprocessor, device


def make_policy_act_fn(policy, libero_processor, preprocessor, postprocessor,
                       device, camera: str, task_description: str):
    """Build an act_fn from a loaded policy for one task.

    The act_fn accepts a raw robosuite observation dict and returns a 7-dim
    numpy action.

    The pipeline replicates the lerobot eval loop (lerobot_eval.py lines 162-185):
      1. Format raw_obs → LiberoEnv-style observation dict
      2. preprocess_observation() → tensor dict with observation.images.*, observation.robot_state
      3. add task string
      4. LiberoProcessorStep → flips images, extracts observation.state (8-dim)
      5. SmolVLA preprocessor → rename, batch, tokenize task, normalize, device
      6. policy.select_action(batch) → action tensor
      7. SmolVLA postprocessor → unnormalize, cpu

    All APIs verified against lerobot 0.4.4 source.
    """
    import torch
    from lerobot.envs.utils import preprocess_observation

    # Map from raw robosuite camera key to LiberoEnv's internal name
    # Verified: LiberoEnv.__init__ camera_name_mapping (libero.py lines 215-220)
    # and _format_raw_obs (line 249): maps agentview_image → "image"
    camera_to_obs = "image"

    def act_fn(raw_obs: dict) -> np.ndarray:
        """Convert raw robosuite obs to policy input, run inference, return action."""
        # Step 1: Format raw_obs like LiberoEnv._format_raw_obs (libero.py lines 245-293)
        # obs_type="pixels_agent_pos" returns both images and robot_state
        image = raw_obs[camera]
        observation = {
            "pixels": {camera_to_obs: image},
            "robot_state": {
                "eef": {
                    "pos": raw_obs["robot0_eef_pos"],
                    "quat": raw_obs["robot0_eef_quat"],
                },
                "gripper": {
                    "qpos": raw_obs["robot0_gripper_qpos"],
                },
            },
        }

        # Step 2: preprocess_observation → tensor dict
        # Verified: lerobot/envs/utils.py lines 49-110
        observation = preprocess_observation(observation)

        # Step 3: Add task string (like add_envs_task but for single env)
        # Verified: lerobot/envs/utils.py lines 156-185
        observation["task"] = [task_description]

        # Step 4: LiberoProcessorStep → flip images, extract state
        # Verified: lerobot/processor/env_processor.py lines 28-83
        observation = libero_processor(observation)

        # Step 5: SmolVLA preprocessor → rename, batch, tokenize, normalize, device
        observation = preprocessor(observation)

        # Step 6: Policy inference
        with torch.inference_mode():
            action = policy.select_action(observation)

        # Step 7: Postprocess → unnormalize, cpu
        action = postprocessor(action)

        # Convert to numpy (squeeze batch dim)
        # action shape: (1, action_dim) → (action_dim,)
        action_np = action.squeeze(0).cpu().numpy()
        return action_np

    return act_fn


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_one_episode(
    env,
    act_fn,
    raw_obs: dict,
    *,
    max_steps: int,
    camera: str,
) -> tuple[list, list, bool]:
    """Step the env, collecting state and video frames.

    Returns:
        (step_states, frames, success)
        step_states: list of (ee_pos, gripper_width, objects) per step
        frames: list of uint8 HWC arrays for video
        success: whether the task succeeded

    Uses libero_state_fn indirectly by reading the same raw obs fields.
    We inline the extraction here rather than calling libero_state_fn because
    we already have the raw obs from the step — no need to call
    _get_observations() again.
    """
    from rolloutlens.envs.libero_state import _to_vec3

    robosuite_env = env.env  # ControlEnv.env → BDDLBaseDomain
    object_names = list(robosuite_env.objects_dict.keys())

    step_states = []
    frames = []
    success = False

    for t in range(max_steps):
        # Capture state from current raw_obs
        ee_pos = _to_vec3(raw_obs["robot0_eef_pos"])
        qpos = raw_obs["robot0_gripper_qpos"]
        gripper_width = float(qpos[0] - qpos[1])
        objects = {name: _to_vec3(raw_obs[f"{name}_pos"]) for name in object_names}
        step_states.append((t, ee_pos, gripper_width, objects))

        # Capture video frame
        if camera in raw_obs:
            frame = raw_obs[camera]
            # Flip both axes for correct orientation (same as LiberoEnv.render)
            frames.append(frame[::-1, ::-1].copy())

        # Step
        action = act_fn(raw_obs)
        raw_obs, _reward, done, _info = env.step(action)

        # Check success via env, not info (info is empty for LIBERO)
        # Verified: env_wrapper.py ControlEnv.check_success (line 103-104)
        success = bool(env.check_success())
        if done or success:
            break

    return step_states, frames, success


def write_video(frames: list, path: Path, fps: int) -> None:
    """Write frames to MP4 using imageio-ffmpeg."""
    import imageio.v3 as iio

    if not frames:
        log.warning("No frames to write for %s", path)
        return

    iio.imwrite(
        str(path),
        np.stack(frames),
        fps=fps,
        codec="libx264",
        plugin="pyav",
    )
    log.info("  Video: %s (%d frames)", path.name, len(frames))


def write_config(out_dir: Path, args: argparse.Namespace) -> None:
    """Write reproducibility config alongside outputs."""
    import importlib.metadata

    def _version(pkg: str) -> str:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return "not installed"

    config = {
        "suite": args.suite,
        "task_ids": args.task_ids,
        "episodes": args.episodes,
        "seed": args.seed,
        "policy": args.policy or "dummy (zero actions)",
        "camera": args.camera,
        "video_fps": args.video_fps,
        "img_size": [args.img_height, args.img_width],
        "versions": {
            "rolloutlens": _version("rolloutlens"),
            "lerobot": _version("lerobot"),
            "hf-libero": _version("hf-libero"),
            "robosuite": _version("robosuite"),
            "mujoco": _version("mujoco"),
        },
    }
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    log.info("Config: %s", config_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load policy once (if specified); act_fn is built per-task because
    # the task description varies.
    policy_state = None
    if args.policy:
        policy_state = load_policy(args.policy)
    else:
        log.info("Using dummy policy (zero actions)")

    max_steps = SUITE_MAX_STEPS.get(args.suite, 500)
    log.info("Suite: %s, max_steps: %d", args.suite, max_steps)

    # Get the task list
    from libero.libero import benchmark
    bench = benchmark.get_benchmark_dict()
    suite = bench[args.suite]()
    n_tasks = len(suite.tasks)
    task_ids = args.task_ids if args.task_ids is not None else list(range(n_tasks))
    log.info("Tasks: %s (%d total in suite)", task_ids, n_tasks)

    write_config(args.out_dir, args)

    from rolloutlens.labeler import label
    from rolloutlens.schema import GoalRegion, RolloutTrace, StepState

    total_success = 0
    total_episodes = 0

    for tid in task_ids:
        log.info("\n--- Task %d ---", tid)
        env, suite_obj, task = make_env(args.suite, tid, args.img_height, args.img_width)
        init_states = load_init_states(suite_obj, tid)

        # Read obj_of_interest for target/goal
        # Verified: bddl_base_domain.py line 129, bddl_utils.py lines 94-96
        ooi = env.env.obj_of_interest

        # Build act_fn for this task
        if policy_state is not None:
            pol, lib_proc, preproc, postproc, dev = policy_state
            act_fn = make_policy_act_fn(
                pol, lib_proc, preproc, postproc, dev,
                camera=args.camera, task_description=task.language,
            )
            # Reset policy action queue between tasks
            pol.reset()
        else:
            act_fn = make_dummy_act_fn()

        for ep in range(args.episodes):
            ep_seed = args.seed + tid * 1000 + ep
            episode_id = f"{args.suite}_t{tid}_e{ep}"
            log.info("  Episode %s (seed=%d)", episode_id, ep_seed)

            # Reset with specific init state
            raw_obs = reset_env(env, init_states, ep, ep_seed)

            # Read goal region from initial state (before any manipulation)
            goal = None
            if len(ooi) >= 2:
                from rolloutlens.envs.libero_state import _to_vec3
                dest_pos = _to_vec3(raw_obs[f"{ooi[1]}_pos"])
                goal = GoalRegion(center=dest_pos, radius=0.05)

            # Record
            t0 = time.time()
            step_states, frames, success = record_one_episode(
                env, act_fn, raw_obs,
                max_steps=max_steps, camera=args.camera,
            )
            elapsed = time.time() - t0

            # Build trace
            steps = [
                StepState(t=t, ee_pos=ee, gripper_width=gw, objects=objs)
                for t, ee, gw, objs in step_states
            ]
            trace = RolloutTrace(
                episode_id=episode_id,
                suite=args.suite,
                task_id=tid,
                instruction=task.language,
                target_object=ooi[0] if ooi else "unknown",
                success=success,
                steps=steps,
                goal=goal,
                policy=args.policy or "dummy",
            )

            # Save trace
            json_path = args.out_dir / f"{episode_id}.json"
            trace.save(json_path)

            # Save video
            video_path = args.out_dir / f"{episode_id}.mp4"
            write_video(frames, video_path, args.video_fps)
            trace.video_path = str(video_path)

            # Label and report
            lb = label(trace)
            total_success += int(success)
            total_episodes += 1

            log.info("  %s | %d steps | %.1fs | label=%s",
                     "SUCCESS" if success else "FAIL",
                     len(steps), elapsed, lb.mode)

        env.close()

    log.info("\n=== Done: %d/%d succeeded ===", total_success, total_episodes)


if __name__ == "__main__":
    main()
