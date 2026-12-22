"""Synthetic traces, one per failure mode, so the labeller is pinned down before real data."""

from rolloutlens import GoalRegion, RolloutTrace, StepState, label
from rolloutlens.report import to_markdown

TGT = (0.5, 0.0, 0.0)
OTHER = (0.3, 0.2, 0.0)
N = 50


def trace(frames, success=False, goal=None):
    """frames: list of (ee_pos, gripper_width, target_pos, other_pos)."""
    steps = [StepState(t=i, ee_pos=ee, gripper_width=g, objects={"bowl": tp, "plate": op})
             for i, (ee, g, tp, op) in enumerate(frames)]
    return RolloutTrace("ep", "libero_spatial", 0, "pick up the bowl", "bowl", success, steps, goal)


def lerp(a, b, k):
    return tuple(x + (y - x) * k for x, y in zip(a, b))


def approach(n=N, end=TGT, grip=0.08):
    start = (0.0, 0.0, 0.3)
    return [(lerp(start, end, i / (n - 1)), grip, TGT, OTHER) for i in range(n)]


def test_success():
    assert label(trace(approach(), success=True)).mode == "success"


def test_never_reached():
    frames = approach(end=(0.3, 0.0, 0.2))  # stops 20 cm short
    lb = label(trace(frames))
    assert lb.mode == "never_reached"
    assert lb.evidence["min_ee_target_dist"] > 0.05


def test_grasp_miss():
    frames = approach(n=30) + [(TGT, 0.0, TGT, OTHER)] * 20  # closes on it, nothing moves
    lb = label(trace(frames))
    assert lb.mode == "grasp_miss" and lb.onset_step == 30


def test_stall():
    frames = approach(n=30) + [(TGT, 0.08, TGT, OTHER)] * 20  # hovers open, never closes
    assert label(trace(frames)).mode == "stall"


def test_wrong_object():
    frames = approach(n=30) + [(TGT, 0.0, TGT, (0.3, 0.2 + 0.005 * i, 0.0)) for i in range(20)]
    lb = label(trace(frames))
    assert lb.mode == "wrong_object" and lb.evidence["moved_object"] == "plate"


def test_drop():
    up = [(TGT, 0.0, (0.5, 0.0, 0.005 * i), OTHER) for i in range(20)]       # lift 10 cm
    down = [(TGT, 0.08, (0.5, 0.0, 0.1 - 0.01 * i), OTHER) for i in range(11)]  # falls back
    lb = label(trace(approach(n=20) + up + down))
    assert lb.mode == "drop" and lb.evidence["peak_height"] > 0.03


def test_placement_miss():
    slide = [(TGT, 0.0, (0.5 + 0.01 * i, 0.0, 0.0), OTHER) for i in range(20)]  # pushed 19 cm along x
    goal = GoalRegion(center=(0.5, 0.4, 0.0), radius=0.05)
    lb = label(trace(approach(n=20) + slide, goal=goal))
    assert lb.mode == "placement_miss" and lb.evidence["final_goal_dist"] > 0.05


def test_roundtrip_and_report(tmp_path):
    t = trace(approach(end=(0.3, 0.0, 0.2)))
    p = tmp_path / "ep.json"
    t.save(p)
    assert label(RolloutTrace.load(p)).mode == "never_reached"
    md = to_markdown([label(t), label(trace(approach(), success=True))])
    assert "never_reached | 1 | 100%" in md and "success: 1 (50%)" in md
