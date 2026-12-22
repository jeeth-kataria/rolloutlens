# RolloutLens

**Robot evals report a success rate. RolloutLens tells you *why* the rest failed.**

Benchmarks like LIBERO tell you a policy succeeded in, say, 80% of episodes, but not why the other 20% failed. RolloutLens
records rollouts with privileged simulator state, labels each failure automatically,
and uses those labels to measure how well VLM judges diagnose failures. That
matters most on real robots, where no simulator state exists.

## Status

Early, built in public. Follow along: [X](#) · [LinkedIn](#)

- [x] Trace schema + rule-based failure labeller (taxonomy v0)
- [ ] Recorder for LeRobot LIBERO (SmolVLA)
- [ ] 300+ labelled rollouts on the HF Hub
- [ ] VLM-judge benchmark against sim labels
- [ ] SO-101 real-robot transfer

## Failure taxonomy v0

| Mode | Rule from sim state |
| --- | --- |
| `wrong_object` | A non-target object moves more than the target |
| `drop` | Target lifted, then falls back |
| `placement_miss` | Target moved, but not into the goal region |
| `grasp_miss` | Gripper closes near the target, target never moves |
| `stall` | Reached the target, never closed, stopped moving |
| `never_reached` | Gripper never gets within 5 cm of the target |

Thresholds are in `rolloutlens.labeler.Thresholds`, and every result should report them.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
rolloutlens label traces/*.json --out labels.jsonl
```

## Layout

```
src/rolloutlens/
  schema.py    RolloutTrace / StepState (JSON in, JSON out)
  recorder.py  record_episode(env, act_fn, state_fn, ...) for any Gymnasium env
  labeler.py   rule-based failure labeller
  report.py    failure breakdown table
  cli.py       `rolloutlens label`
scripts/
  kaggle_setup.md   getting LeRobot + LIBERO + SmolVLA running on a free GPU
```

## License

Apache-2.0
