#!/usr/bin/env python3
"""Inspect LIBERO sim state through LeRobot's LiberoEnv.

Loads one libero_spatial task, resets, steps 10 times with zero actions,
and prints everything we need for state_fn:
  - observation keys and shapes
  - info keys
  - robosuite sim body names and world positions
  - end-effector position and gripper finger positions
  - objects_dict / fixtures_dict / obj_of_interest from LIBERO

Run on Kaggle/Colab (Linux + GPU) after `pip install lerobot[libero]`.
"""

from __future__ import annotations

import sys

import numpy as np

# ---------------------------------------------------------------------------
# 1. Imports — verified against lerobot 0.4.4 and hf-libero 0.1.6 source
# ---------------------------------------------------------------------------
# lerobot/envs/libero.py lines 29-30
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

# lerobot/envs/libero.py line 81-82
DUMMY_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


def fmt_array(a: np.ndarray | list, decimals: int = 5) -> str:
    """Pretty-print a small array."""
    if isinstance(a, np.ndarray):
        return np.array2string(a, precision=decimals, suppress_small=True)
    return str(a)


def print_section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def main() -> None:
    # ------------------------------------------------------------------
    # 2. Load one libero_spatial task
    #    Verified: benchmark.get_benchmark_dict() returns registered suites
    #    (hf-libero benchmark/__init__.py lines 19-24, 172-176)
    # ------------------------------------------------------------------
    print_section("Loading libero_spatial suite")
    bench = benchmark.get_benchmark_dict()
    suite = bench["libero_spatial"]()
    print(f"Suite: libero_spatial, {len(suite.tasks)} tasks")
    task = suite.get_task(0)
    print(f"Task 0: {task.name}")
    print(f"  language: {task.language}")

    # ------------------------------------------------------------------
    # 3. Create the env (same as LiberoEnv._make_envs_task)
    #    Verified: env_wrapper.py OffScreenRenderEnv → ControlEnv
    #    (hf-libero env_wrapper.py lines 152-161, 11-81)
    # ------------------------------------------------------------------
    import os
    from pathlib import Path

    from libero.libero import get_libero_path

    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    print(f"  bddl_file: {task_bddl_file}")

    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        camera_heights=128,
        camera_widths=128,
    )

    # ------------------------------------------------------------------
    # 4. Reset and get initial observation
    #    Verified: ControlEnv.reset() → self.env.reset() (env_wrapper.py line 91-101)
    # ------------------------------------------------------------------
    print_section("Reset")
    raw_obs = env.reset()

    # ------------------------------------------------------------------
    # 5. Observation keys and shapes
    # ------------------------------------------------------------------
    print_section("Observation keys (from env.reset())")
    for key in sorted(raw_obs.keys()):
        val = raw_obs[key]
        if isinstance(val, np.ndarray):
            print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
        else:
            print(f"  {key}: type={type(val).__name__}, value={val}")

    # ------------------------------------------------------------------
    # 6. Step 10 times with dummy action, collect info
    # ------------------------------------------------------------------
    print_section("Stepping 10 times with zero action")
    for step_i in range(10):
        # ControlEnv.step → self.env.step(action) (env_wrapper.py line 87-88)
        raw_obs, reward, done, info = env.step(DUMMY_ACTION)
        if step_i == 0:
            print(f"\n  Info keys (step 0): {sorted(info.keys())}")
            for k, v in sorted(info.items()):
                if isinstance(v, np.ndarray):
                    print(f"    {k}: shape={v.shape}")
                else:
                    print(f"    {k}: {v}")

    # ------------------------------------------------------------------
    # 7. End-effector position from raw_obs
    #    Verified: lerobot/envs/libero.py _format_raw_obs lines 251-259
    #    Keys: robot0_eef_pos (3,), robot0_eef_quat (4,),
    #           robot0_gripper_qpos (2,), robot0_gripper_qvel (2,)
    # ------------------------------------------------------------------
    print_section("End-effector and gripper from raw_obs")
    for key in [
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
        "robot0_gripper_qvel",
        "robot0_joint_pos",
        "robot0_joint_vel",
    ]:
        if key in raw_obs:
            print(f"  {key}: {fmt_array(raw_obs[key])}")
        else:
            print(f"  {key}: NOT FOUND in raw_obs")

    # ------------------------------------------------------------------
    # 8. Access the underlying robosuite sim
    #    Verified: ControlEnv.sim property → self.env.sim (env_wrapper.py line 115-116)
    #    sim is a robosuite MjSim wrapping MuJoCo
    # ------------------------------------------------------------------
    print_section("Robosuite sim object")
    sim = env.sim  # ControlEnv.sim → self.env.sim
    print(f"  type(sim): {type(sim)}")
    print(f"  type(sim.model): {type(sim.model)}")
    print(f"  type(sim.data): {type(sim.data)}")

    # ------------------------------------------------------------------
    # 9. Body names and world positions
    #    Verified: bddl_base_domain.py line 514 uses sim.data.body_xpos[body_id]
    #    sim.model.body_name2id used at line 420-421
    # ------------------------------------------------------------------
    print_section("All body names and world positions")

    # TODO(verify): The way to enumerate body names differs between
    # robosuite versions. Try sim.model.body_names first (older robosuite),
    # then fall back to iterating with sim.model.body_id2name (mujoco-py)
    # or the raw mujoco model.
    body_names = None
    try:
        # robosuite ≤1.4 (mujoco-py style): sim.model.body_names is a tuple/list
        body_names = sim.model.body_names
        print(f"  (accessed via sim.model.body_names, count={len(body_names)})")
    except AttributeError:
        pass

    if body_names is None:
        try:
            # Newer MuJoCo bindings: iterate by count
            n_bodies = sim.model.nbody  # TODO(verify): attribute name
            body_names = []
            for i in range(n_bodies):
                name = sim.model.body_id2name(i)  # TODO(verify)
                body_names.append(name)
            print(f"  (accessed via body_id2name loop, count={len(body_names)})")
        except Exception as e:
            print(f"  Could not enumerate body names: {e}")
            body_names = []

    for name in body_names:
        try:
            bid = sim.model.body_name2id(name)
            pos = sim.data.body_xpos[bid]
            print(f"  {name:40s} id={bid:3d}  pos={fmt_array(pos)}")
        except Exception as e:
            print(f"  {name:40s} ERROR: {e}")

    # ------------------------------------------------------------------
    # 10. LIBERO objects_dict, fixtures_dict, obj_of_interest
    #     Verified: bddl_base_domain.py lines 104-106, 129
    #     ControlEnv.env is the BDDLBaseDomain instance
    # ------------------------------------------------------------------
    print_section("LIBERO objects_dict (movable objects)")
    robosuite_env = env.env  # ControlEnv.env → the BDDLBaseDomain subclass
    for name, obj in robosuite_env.objects_dict.items():
        bid = robosuite_env.obj_body_id.get(name)
        pos = sim.data.body_xpos[bid] if bid is not None else "N/A"
        print(f"  {name:30s} body_id={bid}  pos={fmt_array(pos)}")
        # Print the root_body name so we know the MuJoCo body name
        print(f"    root_body={getattr(obj, 'root_body', 'UNKNOWN')}")

    print_section("LIBERO fixtures_dict (fixed objects)")
    for name, obj in robosuite_env.fixtures_dict.items():
        bid = robosuite_env.obj_body_id.get(name)
        pos = sim.data.body_xpos[bid] if bid is not None else "N/A"
        print(f"  {name:30s} body_id={bid}  pos={fmt_array(pos)}")
        print(f"    root_body={getattr(obj, 'root_body', 'UNKNOWN')}")

    print_section("obj_of_interest (from BDDL)")
    print(f"  {robosuite_env.obj_of_interest}")

    # ------------------------------------------------------------------
    # 11. Gripper finger joint positions (for gripper_width)
    #     Verified: lerobot/envs/libero.py line 199 — robot0_gripper_qpos is (2,)
    #     These are the two finger joint positions; their difference or sum
    #     gives the gripper opening width.
    # ------------------------------------------------------------------
    print_section("Gripper finger details")
    robot = robosuite_env.robots[0]
    print(f"  robot type: {type(robot)}")
    print(f"  robot name: {robot.name}")
    # TODO(verify): robot.gripper attribute and its joint names
    gripper = getattr(robot, "gripper", None)
    if gripper is not None:
        print(f"  gripper type: {type(gripper)}")
        # Try to get gripper joint names
        for attr in ["joints", "joint_names", "actuator_joint_names"]:
            val = getattr(gripper, attr, None)
            if val is not None:
                print(f"  gripper.{attr}: {val}")
    else:
        print("  robot.gripper: NOT FOUND")

    # Also try via the robot model
    # TODO(verify): robot.robot_model gripper attribute
    rmodel = getattr(robot, "robot_model", None)
    if rmodel is not None:
        print(f"  robot_model type: {type(rmodel)}")
        gripper_model = getattr(rmodel, "gripper", None)
        if gripper_model is not None:
            print(f"  robot_model.gripper type: {type(gripper_model)}")

    # Print raw gripper qpos values to understand the range
    gq = raw_obs.get("robot0_gripper_qpos")
    if gq is not None:
        print(f"\n  robot0_gripper_qpos (last step): {fmt_array(gq)}")
        print(f"  Sum (possible width proxy): {gq.sum():.5f}")
        print(f"  Diff: {abs(gq[0] - gq[1]):.5f}")

    # ------------------------------------------------------------------
    # 12. Summary
    # ------------------------------------------------------------------
    print_section("Summary for state_fn implementation")
    print("""
  EE position:   raw_obs["robot0_eef_pos"] — (3,) float64, world frame, metres
  Gripper width:  raw_obs["robot0_gripper_qpos"] — (2,) finger joint positions
                  → need to determine: sum? diff? or just qpos[0]?
                  Run this script and check the values.
  Object poses:   sim.data.body_xpos[env.env.obj_body_id[name]] — (3,) world frame
                  Alternative: iterate env.env.objects_dict for movable objects.
  Task target:    env.env.obj_of_interest — list of object names from BDDL.
  Success:        env.check_success() (ControlEnv method, env_wrapper.py line 103-104)
    """)

    env.close()
    print("Done.")


if __name__ == "__main__":
    main()
