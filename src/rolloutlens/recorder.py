"""Record one episode as a RolloutTrace.

Deliberately generic: it takes any Gymnasium-style env, a function that maps an
observation to an action, and a `state_fn` that pulls privileged sim state.

Week-1 job: write `state_fn` for LeRobot's LIBERO env. Start by printing
`obs.keys()`, `info.keys()` and `env.unwrapped` attributes after one step, then
find the robosuite sim underneath to read object poses and gripper width.
"""

from __future__ import annotations

from typing import Any, Callable

from .schema import GoalRegion, RolloutTrace, StepState, Vec3

# state_fn(env, obs, info) -> (ee_pos, gripper_width, {object_name: position})
StateFn = Callable[[Any, Any, dict], tuple[Vec3, float, dict[str, Vec3]]]


def record_episode(
    env: Any,
    act_fn: Callable[[Any], Any],
    state_fn: StateFn,
    *,
    episode_id: str,
    suite: str,
    task_id: int,
    instruction: str,
    target_object: str,
    goal: GoalRegion | None = None,
    policy: str = "",
    max_steps: int = 600,
    seed: int | None = None,
) -> RolloutTrace:
    obs, info = env.reset(seed=seed)
    steps: list[StepState] = []
    success = False
    for t in range(max_steps):
        ee, grip, objs = state_fn(env, obs, info)
        steps.append(StepState(t=t, ee_pos=tuple(ee), gripper_width=float(grip),
                               objects={k: tuple(v) for k, v in objs.items()}))
        obs, _reward, terminated, truncated, info = env.step(act_fn(obs))
        success = bool(info.get("is_success", False))
        if terminated or truncated or success:
            break
    return RolloutTrace(
        episode_id=episode_id, suite=suite, task_id=task_id, instruction=instruction,
        target_object=target_object, success=success, steps=steps, goal=goal, policy=policy,
    )
