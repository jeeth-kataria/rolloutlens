# AGENTS.md: RolloutLens

Brief for coding agents (Claude Code, Codex, Cursor, Antigravity, etc.) working in this repo.
If your tool reads `CLAUDE.md` instead, copy or symlink this file: `ln -s AGENTS.md CLAUDE.md`.

## 1. What this project is

RolloutLens explains **why** robot policies fail. Steps:

1. **Record** policy rollouts (LeRobot + LIBERO sim, SmolVLA first), saving per-step privileged sim
   state (end-effector pose, gripper width, object poses) plus video.
2. **Label** each failure with a rule-based labeller that uses that state (no human labels).
3. **Judge bench**: run VLM judges on the same videos and score them against the sim labels.
4. **Report**: failure breakdowns, clips per failure mode.
5. **Real robot (from Mar 2027)**: run the best judge on SO-101 rollouts, which have no sim state.

The maintainer builds in public and has **about 14 hrs/week**. Favour small, shippable, well-tested
increments over big rewrites. Each milestone should produce something postable: a number, a chart or a clip.

## 2. Hard constraints

- **Compute:** no local GPU. GPU work runs on free Kaggle/Colab (T4/P100). The core package
  (`schema`, `labeler`, `report`, `cli`) must run **CPU-only with zero heavy dependencies**. Put
  heavy deps (`lerobot`, `torch`, VLM SDKs) behind optional extras and lazy imports.
- **Budget:** ₹0 until Feb/Mar 2027. Use free tiers (Gemini free tier, local Qwen-VL on Kaggle).
  Never write code that makes paid API calls by default. Rollout counts sent to judges need a cap.
- **Language:** Python 3.10+. The maintainer is not strong in C/C++, so don't introduce C/C++ or CUDA code.
- **Platform:** LIBERO via LeRobot requires Linux (the `hf-libero` wheel has a Linux-only
  platform marker). MuJoCo itself runs on macOS, but LIBERO sim work must run on
  Linux with `MUJOCO_GL=egl` (or `osmesa`) for headless rendering.

## 3. Rules for agents

1. **Never invent LeRobot, LIBERO or robosuite APIs.** These libraries change between versions. Before
   using an attribute, flag or function, verify it: read the installed source (`python -c "import
   lerobot, inspect; ..."`), run `--help`, or print `dir()`. If you can't verify it, write a clearly
   marked `TODO(verify)` and say so in your summary.
2. **Tests first for logic.** Every labeller rule, metric and parser gets a synthetic-trace test in
   `tests/`. `pytest -q` must pass before you finish.
3. **Don't silently change the taxonomy or thresholds.** `MODES` and `Thresholds` in `labeler.py`
   are part of the published results. Changing them needs a note in `CHANGELOG.md` and a
   test update, and must be called out in your summary.
4. **Keep the schema backward-compatible.** `RolloutTrace` JSON files already on disk or on the HF Hub must
   still load. Add only optional fields with defaults.
5. **Small diffs.** One milestone task per change. Don't refactor unrelated code.
6. **No secrets in the repo.** API keys come from env vars (`GEMINI_API_KEY`, `HF_TOKEN`).
7. **Reproducibility:** every experiment script takes `--seed` and writes its config
   (policy id, suite, thresholds, package versions) next to its outputs.
8. **Summarise at the end:** what changed, how you verified it, what's unverified, and the next step.

## 4. Repo layout

```
src/rolloutlens/
  schema.py     RolloutTrace / StepState / GoalRegion; JSON save/load
  recorder.py   record_episode(env, act_fn, state_fn, ...) for any Gymnasium env
  labeler.py    rule-based failure labeller (MODES, Thresholds, label())
  report.py     failure breakdown -> markdown
  cli.py        `rolloutlens label ...`
tests/          pytest, synthetic traces only (no sim needed)
scripts/        Kaggle/Colab setup and experiment entry points
notes/          maintainer's study notes (don't edit unless asked)
```

Planned additions, in milestone order: `envs/libero_state.py`, `video.py`, `judges/`,
`metrics.py`, `dashboard/`, `real/`.

## 5. Commands

```bash
pip install -e ".[dev]"          # core + pytest (CPU only)
pytest -q                        # must pass
rolloutlens label traces/*.json --out labels.jsonl
```

Kaggle setup: see `scripts/kaggle_setup.md`.

## 6. Failure taxonomy v0 (checked in order; first match wins)

| Mode | Rule from sim state |
| --- | --- |
| success | episode succeeded |
| wrong_object | a non-target object moved more than the target |
| drop | target lifted > `lifted`, then fell > `drop_fall` from its peak |
| placement_miss | target moved > `moved`, but not to the goal |
| grasp_miss | gripper closed within `reach` of the target, target never moved |
| stall | reached the target, never closed, EE path in last `stall_frac` < `stall_motion` |
| never_reached | EE never within `reach` of the target |
| unknown | none of the above |

Every label also stores `onset_step` (the step where the failure began) and an `evidence` dict.

## 7. Milestones and acceptance criteria

### M1: LIBERO recorder (target: 28 Dec 2026)
- `envs/libero_state.py`: `state_fn(env, obs, info)` returning EE pos, gripper width and object
  positions for LIBERO tasks, read from the underlying robosuite sim (verified, not guessed).
- Per-task mapping from LIBERO task to `target_object` (and goal region where the task defines one).
- `scripts/record_libero.py --policy HuggingFaceVLA/smolvla_libero --suite libero_spatial --episodes N --seed S`
  writes one `RolloutTrace` JSON per episode plus an MP4.
- **Done when:** 20 rollouts are recorded on Kaggle, the labeller runs on them, and the maintainer has checked 10
  videos by eye against their labels.

### M2: Labelled dataset (target: 15 Feb 2027, hard gate)
- 300+ labelled rollouts across at least 2 LIBERO suites. Add LIBERO-Plus perturbations if failures are < 15%.
- Threshold tuning script: label agreement against a small hand-checked set (precision/recall per mode).
- Push to the HF Hub as a dataset with a dataset card (schema, thresholds, policy, versions).
- **Done when:** the dataset is public and `report.py` gives the failure breakdown per suite.

### M3: Judge bench (target: early Mar 2027)
- `judges/base.py`: a `Judge` protocol: `judge(video_frames, instruction) -> {outcome, failure_type, onset_step, confidence}`.
- Implementations: Gemini (free tier) and Qwen2.5-VL (local on Kaggle). Strict JSON output with retry on parse failure.
- `metrics.py`: outcome accuracy, failure-type accuracy (macro F1), onset-step error, TPR/TNR on success.
- Variants to compare: number of frames, adding the wrist camera, and a two-stage observer/localizer judge.
- **Done when:** a results table plus one chart per variant, reproducible from a single script.

### M4: Dashboard (alongside M3)
- Static HTML report or HF Space: breakdown per task, a clip per failure mode, judge vs sim disagreements.

### M5: Real robot (Mar–Apr 2027, after the SO-101 arrives)
- Record SO-101 rollouts with LeRobot. Run the best judge from M3 and hand-label a subset to measure transfer.
- Use the diagnoses to pick targeted demos, fine-tune SmolVLA, and report the before/after success rate.

### M6: Upstream contribution
- At least one LeRobot PR, e.g. optional per-step sim-state export in the LIBERO eval wrapper.
  Follow LeRobot's CONTRIBUTING guide, and open an issue first.

## 8. Style

- Type hints everywhere. Dataclasses for data. Pure functions where possible.
- Docstrings say *why*, not just what.
- Units in names or comments (metres, steps). World frame unless stated.
- No print-debugging left in library code. Use `logging`.
- Explain every magic number, or move it into `Thresholds`.

## 9. Current task

**M1.** Start by discovering where LIBERO exposes sim state through LeRobot's env (see `scripts/kaggle_setup.md` step 5),
then implement `envs/libero_state.py` and `scripts/record_libero.py`. Ask before changing the schema.
