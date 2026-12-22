"""Rule-based failure labeller driven by simulator state.

Taxonomy v0 (checked in this order; first match wins):

    success         episode succeeded
    wrong_object    a non-target object moved more than the target
    drop            target lifted, then fell back before success
    placement_miss  target moved, but did not end in the goal region
    grasp_miss      gripper closed near the target, target never moved
    stall           reached the target, never closed on it, then stopped moving
    never_reached   gripper never came within reach of the target
    unknown         none of the above

Thresholds live in Thresholds so they can be tuned per suite and reported
alongside results. Tune them by checking labelled videos by eye, not by guessing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .schema import RolloutTrace, Vec3

MODES = (
    "success",
    "wrong_object",
    "drop",
    "placement_miss",
    "grasp_miss",
    "stall",
    "never_reached",
    "unknown",
)


@dataclass(frozen=True)
class Thresholds:
    reach: float = 0.05          # m: EE within this of target counts as "reached"
    moved: float = 0.02          # m: object displacement that counts as "moved"
    lifted: float = 0.03         # m: target z rise that counts as "lifted"
    drop_fall: float = 0.02      # m: fall from peak height that counts as a drop
    closed_width: float = 0.02   # m: gripper width at or below this is "closed"
    stall_frac: float = 0.2      # final fraction of the episode checked for stalling
    stall_motion: float = 0.01   # m: total EE path length in that window = stalled


@dataclass
class Label:
    mode: str
    onset_step: int | None
    evidence: dict = field(default_factory=dict)


def _dist(a: Vec3, b: Vec3) -> float:
    return math.dist(a, b)


def _xy_dist(a: Vec3, b: Vec3) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def label(trace: RolloutTrace, th: Thresholds = Thresholds()) -> Label:
    steps = trace.steps
    if trace.success:
        return Label("success", None)
    if not steps:
        return Label("unknown", None, {"reason": "empty trace"})

    tgt = trace.target_object
    p0 = steps[0].objects[tgt]

    # Displacement of every object over the episode.
    max_disp: dict[str, float] = {}
    first_move: dict[str, int | None] = {}
    for name, start in steps[0].objects.items():
        best, first = 0.0, None
        for s in steps:
            d = _dist(s.objects[name], start)
            best = max(best, d)
            if first is None and d > th.moved:
                first = s.t
        max_disp[name], first_move[name] = best, first

    tgt_disp = max_disp[tgt]
    others = {k: v for k, v in max_disp.items() if k != tgt}
    ev = {"target_max_disp": round(tgt_disp, 4)}

    # 1. wrong_object
    if others:
        worst = max(others, key=others.get)
        if others[worst] > th.moved and others[worst] > tgt_disp:
            ev.update(moved_object=worst, moved_disp=round(others[worst], 4))
            return Label("wrong_object", first_move[worst], ev)

    # 2. drop: lifted, then fell from its peak
    heights = [s.objects[tgt][2] - p0[2] for s in steps]
    peak_i = max(range(len(heights)), key=heights.__getitem__)
    if heights[peak_i] > th.lifted:
        for i in range(peak_i + 1, len(steps)):
            if heights[peak_i] - heights[i] > th.drop_fall:
                ev.update(peak_height=round(heights[peak_i], 4))
                return Label("drop", steps[i].t, ev)

    # 3. placement_miss: target moved but not into the goal
    if tgt_disp > th.moved:
        final = steps[-1].objects[tgt]
        if trace.goal is not None:
            ev["final_goal_dist"] = round(_xy_dist(final, trace.goal.center), 4)
        return Label("placement_miss", steps[-1].t, ev)

    # Reach and grasp analysis (target never moved from here on).
    ee_d = [_dist(s.ee_pos, s.objects[tgt]) for s in steps]
    closest_i = min(range(len(ee_d)), key=ee_d.__getitem__)
    ev["min_ee_target_dist"] = round(ee_d[closest_i], 4)

    # 4. grasp_miss: closed near the target, target never moved
    for s, d in zip(steps, ee_d):
        if d <= th.reach and s.gripper_width <= th.closed_width:
            return Label("grasp_miss", s.t, ev)

    reached = ee_d[closest_i] <= th.reach

    # 5. stall: reached, never closed, little EE motion at the end
    if reached:
        start = int(len(steps) * (1 - th.stall_frac))
        tail = steps[start:]
        path = sum(_dist(a.ee_pos, b.ee_pos) for a, b in zip(tail, tail[1:]))
        ev["tail_ee_path"] = round(path, 4)
        if path < th.stall_motion:
            return Label("stall", tail[0].t, ev)
        return Label("unknown", None, ev)

    # 6. never_reached
    return Label("never_reached", steps[closest_i].t, ev)
