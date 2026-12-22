# Week 1: LeRobot + LIBERO + SmolVLA on a free Kaggle GPU

Goal: one `lerobot-eval` run that finishes, then locate the sim state for `state_fn`.

## 1. Notebook settings
- Accelerator: GPU T4 x2 (or P100). Internet: on.

## 2. Install (one cell)
```bash
!git clone https://github.com/huggingface/lerobot.git
%cd lerobot
!pip install -e ".[libero,smolvla]"
```

## 3. Headless rendering
```python
import os
os.environ["MUJOCO_GL"] = "egl"   # if EGL fails, try "osmesa" (apt-get install -y libosmesa6-dev)
```

## 4. Smoke test (2 episodes)
```bash
!lerobot-eval \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.batch_size=1 \
  --eval.n_episodes=2
```
Flags change between LeRobot versions: if one is rejected, check `lerobot-eval --help`
and the LIBERO page of the LeRobot docs rather than guessing.

## 5. Find the sim state
After one `env.step(...)`, print:
```python
print(obs.keys()); print(info.keys())
u = env.unwrapped; print(type(u)); print([a for a in dir(u) if not a.startswith("_")])
```
You want: end-effector position, gripper width, and every object's position.
In robosuite these come from the underlying `sim.data` (body positions by name).
Write them into `state_fn(env, obs, info)` and call `rolloutlens.recorder.record_episode`.

## If it won't run by 28 Dec
Try Colab, then fall back to MetaWorld (`--env.type=metaworld`), which is lighter.
