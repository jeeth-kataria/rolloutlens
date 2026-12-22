"""Tests for envs/libero_state.py using mock objects.

These tests verify the extraction logic without needing LIBERO or numpy.
The mock objects replicate the env hierarchy verified on 2026-12-22:
    LiberoEnv._env (ControlEnv) .env (BDDLBaseDomain)
"""

import array

import pytest

from rolloutlens.envs.libero_state import (
    get_goal_region,
    get_instruction,
    get_movable_object_names,
    get_target_object,
    libero_state_fn,
)
from rolloutlens.schema import GoalRegion


# ---------------------------------------------------------------------------
# Lightweight stand-in for numpy arrays (supports indexing and tuple())
# ---------------------------------------------------------------------------

class FakeArray(list):
    """A plain list that behaves enough like an ndarray for state_fn."""

    def __init__(self, values):
        super().__init__(float(v) for v in values)


# ---------------------------------------------------------------------------
# Mock env hierarchy
# ---------------------------------------------------------------------------

class MockRobosuiteEnv:
    """Mimics the BDDLBaseDomain attributes we read."""

    def __init__(
        self,
        objects_dict: dict[str, object] | None = None,
        obj_of_interest: list[str] | None = None,
        raw_obs: dict | None = None,
    ):
        self.objects_dict = objects_dict or {}
        self.obj_of_interest = obj_of_interest or []
        self._raw_obs = raw_obs or {}

    def _get_observations(self) -> dict:
        return self._raw_obs


class MockControlEnv:
    """Mimics OffScreenRenderEnv / ControlEnv."""

    def __init__(self, robosuite_env: MockRobosuiteEnv):
        self.env = robosuite_env


class MockLiberoEnv:
    """Mimics LeRobot's LiberoEnv."""

    def __init__(self, control_env: MockControlEnv, task_description: str = ""):
        self._env = control_env
        self.task_description = task_description


def _make_env(
    ee_pos=(0.1, 0.2, 0.3),
    gripper_qpos=(0.04, -0.04),
    object_positions=None,
    obj_of_interest=None,
    task_description="pick up the bowl",
):
    """Build a full mock env with sensible defaults."""
    if object_positions is None:
        object_positions = {
            "bowl_1": (0.5, 0.0, 0.9),
            "plate_1": (0.1, 0.2, 0.9),
        }
    if obj_of_interest is None:
        obj_of_interest = ["bowl_1", "plate_1"]

    raw_obs = {
        "robot0_eef_pos": FakeArray(ee_pos),
        "robot0_gripper_qpos": FakeArray(gripper_qpos),
    }
    # Add per-object position keys (matches robosuite observable naming)
    for name, pos in object_positions.items():
        raw_obs[f"{name}_pos"] = FakeArray(pos)

    # objects_dict just needs keys; values aren't used by state_fn
    objects_dict = {name: object() for name in object_positions}

    robosuite_env = MockRobosuiteEnv(
        objects_dict=objects_dict,
        obj_of_interest=obj_of_interest,
        raw_obs=raw_obs,
    )
    control_env = MockControlEnv(robosuite_env)
    return MockLiberoEnv(control_env, task_description)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLiberoStateFn:

    def test_ee_pos(self):
        env = _make_env(ee_pos=(0.1, 0.2, 1.17))
        ee, _, _ = libero_state_fn(env, {}, {})
        assert ee == pytest.approx((0.1, 0.2, 1.17))

    def test_gripper_width_open(self):
        """Open Panda gripper: qpos ≈ (+0.04, -0.04), width ≈ 0.08."""
        env = _make_env(gripper_qpos=(0.04, -0.04))
        _, width, _ = libero_state_fn(env, {}, {})
        assert width == pytest.approx(0.08)

    def test_gripper_width_closed(self):
        """Closed gripper: both joints near zero, width ≈ 0."""
        env = _make_env(gripper_qpos=(0.001, -0.001))
        _, width, _ = libero_state_fn(env, {}, {})
        assert width == pytest.approx(0.002)

    def test_object_positions(self):
        positions = {"bowl_1": (0.5, 0.0, 0.9), "plate_1": (0.1, 0.2, 0.9)}
        env = _make_env(object_positions=positions)
        _, _, objects = libero_state_fn(env, {}, {})
        assert set(objects.keys()) == {"bowl_1", "plate_1"}
        assert objects["bowl_1"] == pytest.approx((0.5, 0.0, 0.9))
        assert objects["plate_1"] == pytest.approx((0.1, 0.2, 0.9))

    def test_returns_tuples_not_arrays(self):
        """Schema requires plain tuples, not numpy arrays."""
        env = _make_env()
        ee, width, objects = libero_state_fn(env, {}, {})
        assert isinstance(ee, tuple)
        assert isinstance(width, float)
        for pos in objects.values():
            assert isinstance(pos, tuple)

    def test_single_object(self):
        env = _make_env(
            object_positions={"mug_1": (0.3, 0.1, 0.95)},
            obj_of_interest=["mug_1"],
        )
        _, _, objects = libero_state_fn(env, {}, {})
        assert list(objects.keys()) == ["mug_1"]


class TestGetTargetObject:

    def test_returns_first_obj_of_interest(self):
        env = _make_env(obj_of_interest=["bowl_1", "plate_1"])
        assert get_target_object(env) == "bowl_1"

    def test_single_obj_of_interest(self):
        env = _make_env(obj_of_interest=["drawer_handle_1"])
        assert get_target_object(env) == "drawer_handle_1"


class TestGetGoalRegion:

    def test_pick_and_place(self):
        """When obj_of_interest has 2 entries, goal is centred on the second."""
        env = _make_env(
            object_positions={"bowl_1": (0.5, 0.0, 0.9), "plate_1": (0.1, 0.2, 0.9)},
            obj_of_interest=["bowl_1", "plate_1"],
        )
        goal = get_goal_region(env, radius=0.05)
        assert goal is not None
        assert goal.center == pytest.approx((0.1, 0.2, 0.9))
        assert goal.radius == 0.05

    def test_no_goal_single_obj(self):
        """Tasks with only one obj_of_interest have no goal region."""
        env = _make_env(obj_of_interest=["drawer_handle_1"])
        assert get_goal_region(env) is None

    def test_custom_radius(self):
        env = _make_env()
        goal = get_goal_region(env, radius=0.10)
        assert goal is not None
        assert goal.radius == 0.10


class TestGetInstruction:

    def test_returns_task_description(self):
        env = _make_env(task_description="pick up the black bowl")
        assert get_instruction(env) == "pick up the black bowl"


class TestGetMovableObjectNames:

    def test_returns_all_keys(self):
        env = _make_env(object_positions={"a": (0, 0, 0), "b": (1, 1, 1)})
        names = get_movable_object_names(env)
        assert set(names) == {"a", "b"}
