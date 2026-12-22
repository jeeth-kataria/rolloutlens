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


def make_policy_act_fn(policy_path: str):
    """Load a HuggingFace policy and return an act_fn.

    This requires GPU and lerobot's policy loading infrastructure.
    """
    # TODO(M1): implement policy loading once we have GPU access on Kaggle.
    # The act_fn needs to:
    #   1. Format raw_obs into the policy's expected input (images + state)
    #   2. Run inference
    #   3. Return a 7-dim action array
    # For now, raise so we don't silently produce dummy-action recordings.
    raise NotImplementedError(
        f"Policy loading not yet implemented for '{policy_path}'. "
        "Use without --policy to record with zero actions (dummy policy)."
    )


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

    # Determine act_fn
    if args.policy:
        act_fn = make_policy_act_fn(args.policy)
    else:
        act_fn = make_dummy_act_fn()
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
