"""Extract privileged simulator state from a LeRobot LiberoEnv.

This is the bridge between the LIBERO sim and RolloutLens's recorder.
Every API call below was verified against the installed source
(lerobot 0.4.4, hf-libero 0.1.6, robosuite 1.4.0) and runtime output
on 2026-12-22. See notes/2026-12-22-libero-state.md for the full trace.

Env hierarchy (verified in env_wrapper.py and lerobot/envs/libero.py):
    LiberoEnv (gymnasium)
      ._env: OffScreenRenderEnv (ControlEnv)
        .env: BDDLBaseDomain subclass (robosuite SingleArmEnv)
          .sim: MjSim (robosuite binding_utils)
          .objects_dict: {name: MujocoObject}  — movable objects
          .fixtures_dict: {name: MujocoObject} — fixed objects
          .obj_body_id: {name: int}            — MuJoCo body id per object
          .obj_of_interest: [str]              — from BDDL :obj_of_interest
"""

from __future__ import annotations

from typing import Any

from rolloutlens.schema import GoalRegion, Vec3


# ---------------------------------------------------------------------------
# state_fn  — matches recorder.StateFn signature
# ---------------------------------------------------------------------------

def libero_state_fn(env: Any, obs: Any, info: dict) -> tuple[Vec3, float, dict[str, Vec3]]:
    """Pull EE pose, gripper width, and object positions from a LiberoEnv.

    Args:
        env: A LeRobot ``LiberoEnv`` (gymnasium wrapper).
        obs: The observation returned by ``env.step()`` — unused here because
             LiberoEnv strips the privileged state from its formatted obs.
             We read directly from the underlying robosuite env instead.
        info: Step info dict — currently empty for LIBERO, unused.

    Returns:
        (ee_pos, gripper_width, objects) matching ``recorder.StateFn``.

    How each value is obtained (all verified at runtime):
        ee_pos:        raw_obs["robot0_eef_pos"]  — (3,) float64, world frame, metres
        gripper_width: raw_obs["robot0_gripper_qpos"][0] - [1]  — metres, open ≈ 0.08
        objects:       raw_obs["{name}_pos"] for each movable object in objects_dict
    """
    raw_obs = _get_raw_obs(env)

    ee_pos: Vec3 = _to_vec3(raw_obs["robot0_eef_pos"])

    # Panda gripper: two finger joints with opposite sign.
    # qpos[0] (left finger) is positive, qpos[1] (right) is negative when open.
    # Width = qpos[0] - qpos[1] ≈ 0.078 m open, ≈ 0 closed.
    qpos = raw_obs["robot0_gripper_qpos"]
    gripper_width = float(qpos[0] - qpos[1])

    robosuite_env = _get_robosuite_env(env)
    objects: dict[str, Vec3] = {}
    for name in robosuite_env.objects_dict:
        objects[name] = _to_vec3(raw_obs[f"{name}_pos"])

    return ee_pos, gripper_width, objects


# ---------------------------------------------------------------------------
# Task metadata helpers
# ---------------------------------------------------------------------------

def get_target_object(env: Any) -> str:
    """Return the name of the object the robot should manipulate.

    For LIBERO tasks this is ``obj_of_interest[0]`` from the BDDL file.
    Verified: bddl_utils.py parses ``:obj_of_interest`` and stores it on the env.
    For libero_spatial task 0, this is ``"akita_black_bowl_1"``.
    """
    return _get_robosuite_env(env).obj_of_interest[0]


def get_goal_region(env: Any, radius: float = 0.05) -> GoalRegion | None:
    """Return a GoalRegion centred on the placement target, if the task has one.

    For pick-and-place tasks (libero_spatial, libero_object), ``obj_of_interest``
    has two entries: [manipulated_object, destination_object]. The goal region is
    centred on the destination's current position (read once at episode start).

    Args:
        env: A LeRobot ``LiberoEnv``.
        radius: Acceptance radius in metres (xy-plane). 0.05 m is a starting
                point; tune against hand-checked videos.

    Returns:
        ``GoalRegion`` or ``None`` if there is no second obj_of_interest.
    """
    robosuite_env = _get_robosuite_env(env)
    ooi = robosuite_env.obj_of_interest
    if len(ooi) < 2:
        return None

    dest_name = ooi[1]
    raw_obs = _get_raw_obs(env)
    pos_key = f"{dest_name}_pos"
    if pos_key not in raw_obs:
        return None

    center: Vec3 = _to_vec3(raw_obs[pos_key])
    return GoalRegion(center=center, radius=radius)


def get_instruction(env: Any) -> str:
    """Return the natural-language task instruction from the BDDL file.

    Verified: LiberoEnv stores it as ``env.task_description``
    (lerobot/envs/libero.py line 233).
    """
    return env.task_description


def get_movable_object_names(env: Any) -> list[str]:
    """Return names of all movable objects in the current task."""
    return list(_get_robosuite_env(env).objects_dict.keys())


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_vec3(arr: Any) -> Vec3:
    """Convert an array-like to a plain-float 3-tuple (JSON-serialisable)."""
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _get_robosuite_env(env: Any) -> Any:
    """Navigate LiberoEnv → ControlEnv → BDDLBaseDomain.

    Verified chain:
        LiberoEnv._env  → OffScreenRenderEnv (ControlEnv)  [libero.py line 153]
        ControlEnv.env  → BDDLBaseDomain subclass           [env_wrapper.py line 56]
    """
    return env._env.env


def _get_raw_obs(env: Any) -> dict:
    """Get the full robosuite observation dict (includes privileged state).

    After ``env.step()``, robosuite has already computed and cached the
    observations. ``_get_observations()`` returns them without recomputation
    when observables haven't been invalidated.

    Verified: bddl_base_domain.py inherits from robosuite SingleArmEnv,
    which provides ``_get_observations()``.
    """
    return _get_robosuite_env(env)._get_observations()
