"""Rollout trace schema: what the recorder writes and the labeller reads.

One RolloutTrace = one episode. Every step stores privileged simulator state,
which is what lets us label failures without a human watching the video.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

Vec3 = tuple[float, float, float]


@dataclass
class StepState:
    t: int
    ee_pos: Vec3                      # end-effector position (m), world frame
    gripper_width: float              # metres; small = closed
    objects: dict[str, Vec3]          # object name -> position (m), world frame


@dataclass
class GoalRegion:
    center: Vec3
    radius: float                     # metres, measured in the xy plane


@dataclass
class RolloutTrace:
    episode_id: str
    suite: str                        # e.g. "libero_spatial"
    task_id: int
    instruction: str
    target_object: str                # key into StepState.objects
    success: bool
    steps: list[StepState] = field(default_factory=list)
    goal: GoalRegion | None = None
    video_path: str | None = None     # filled by the recorder; used by the VLM judge later
    policy: str = ""                  # e.g. "HuggingFaceVLA/smolvla_libero"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def from_dict(cls, d: dict) -> "RolloutTrace":
        steps = [
            StepState(
                t=s["t"],
                ee_pos=tuple(s["ee_pos"]),
                gripper_width=s["gripper_width"],
                objects={k: tuple(v) for k, v in s["objects"].items()},
            )
            for s in d.get("steps", [])
        ]
        goal = d.get("goal")
        return cls(
            episode_id=d["episode_id"],
            suite=d["suite"],
            task_id=d["task_id"],
            instruction=d["instruction"],
            target_object=d["target_object"],
            success=d["success"],
            steps=steps,
            goal=GoalRegion(tuple(goal["center"]), goal["radius"]) if goal else None,
            video_path=d.get("video_path"),
            policy=d.get("policy", ""),
        )

    @classmethod
    def load(cls, path: str | Path) -> "RolloutTrace":
        return cls.from_dict(json.loads(Path(path).read_text()))
