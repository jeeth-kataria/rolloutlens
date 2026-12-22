# LIBERO sim state inspection (2026-12-22)

Output of `scripts/inspect_libero.py` on macOS (Darwin, CPU, `MUJOCO_GL=cgl`).
Packages: lerobot 0.4.4, hf-libero 0.1.6, robosuite 1.4.0, mujoco 3.3.7.

## Observation keys (from env.reset())

```
agentview_image:                      shape=(128, 128, 3), dtype=uint8
akita_black_bowl_1_pos:               shape=(3,), dtype=float64
akita_black_bowl_1_quat:              shape=(4,), dtype=float64
akita_black_bowl_1_to_robot0_eef_pos: shape=(3,), dtype=float64
akita_black_bowl_1_to_robot0_eef_quat: shape=(4,), dtype=float32
akita_black_bowl_2_pos:               shape=(3,), dtype=float64
akita_black_bowl_2_quat:              shape=(4,), dtype=float64
akita_black_bowl_2_to_robot0_eef_pos: shape=(3,), dtype=float64
akita_black_bowl_2_to_robot0_eef_quat: shape=(4,), dtype=float32
cookies_1_pos:                        shape=(3,), dtype=float64
cookies_1_quat:                       shape=(4,), dtype=float64
cookies_1_to_robot0_eef_pos:          shape=(3,), dtype=float64
cookies_1_to_robot0_eef_quat:         shape=(4,), dtype=float32
glazed_rim_porcelain_ramekin_1_pos:   shape=(3,), dtype=float64
glazed_rim_porcelain_ramekin_1_quat:  shape=(4,), dtype=float64
glazed_rim_porcelain_ramekin_1_to_robot0_eef_pos: shape=(3,), dtype=float64
glazed_rim_porcelain_ramekin_1_to_robot0_eef_quat: shape=(4,), dtype=float32
object-state:                         shape=(70,), dtype=float64
plate_1_pos:                          shape=(3,), dtype=float64
plate_1_quat:                         shape=(4,), dtype=float64
plate_1_to_robot0_eef_pos:            shape=(3,), dtype=float64
plate_1_to_robot0_eef_quat:           shape=(4,), dtype=float32
robot0_eef_pos:                       shape=(3,), dtype=float64
robot0_eef_quat:                      shape=(4,), dtype=float64
robot0_eye_in_hand_image:             shape=(128, 128, 3), dtype=uint8
robot0_gripper_qpos:                  shape=(2,), dtype=float64
robot0_gripper_qvel:                  shape=(2,), dtype=float64
robot0_joint_pos:                     shape=(7,), dtype=float64
robot0_joint_pos_cos:                 shape=(7,), dtype=float64
robot0_joint_pos_sin:                 shape=(7,), dtype=float64
robot0_joint_vel:                     shape=(7,), dtype=float64
robot0_proprio-state:                 shape=(39,), dtype=float64
```

## Info keys (step 0)

Empty list — `info` has no keys after `ControlEnv.step()`.

## End-effector and gripper

```
robot0_eef_pos:      [-0.20846  0.       1.17328]
robot0_eef_quat:     [ 0.9996   0.00025 -0.0284  -0.00001]
robot0_gripper_qpos: [ 0.03873 -0.03873]   (sum=0.00, diff=0.07746)
robot0_gripper_qvel: [ 0.00319 -0.00319]
robot0_joint_pos:    [ 0.      -0.16104  0.      -2.4446   0.       2.22675  0.7854]
```

**Gripper width:** `robot0_gripper_qpos` has two finger joints with opposite sign.
- `qpos[0]` = +0.03873 (left finger)
- `qpos[1]` = -0.03873 (right finger)
- **Width = qpos[0] - qpos[1]** = 0.07746 m (fully open Panda gripper ~0.08 m, so this is correct)
- Closed → both approach 0 → width ≈ 0

## Sim object types

```
type(sim):       robosuite.utils.binding_utils.MjSim
type(sim.model): robosuite.utils.binding_utils.MjModel
type(sim.data):  robosuite.utils.binding_utils.MjData
```

Body names accessed via `sim.model.body_names` (38 total).

## All body names and world positions

```
world                                    id=  0  pos=[0. 0. 0.]
table                                    id=  1  pos=[0.    0.    0.875]
robot0_base                              id=  2  pos=[-0.66   0.     0.912]
robot0_link0                             id=  3  pos=[-0.66   0.     0.912]
robot0_link1                             id=  4  pos=[-0.66   0.     1.245]
robot0_link2                             id=  5  pos=[-0.66   0.     1.245]
robot0_link3                             id=  6  pos=[-0.71067 -0.       1.55691]
robot0_link4                             id=  7  pos=[-0.62924  0.       1.57014]
robot0_link5                             id=  8  pos=[-0.28477  0.       1.38145]
robot0_link6                             id=  9  pos=[-0.28477  0.       1.38145]
robot0_link7                             id= 10  pos=[-0.19691  0.       1.37645]
robot0_right_hand                        id= 11  pos=[-0.20296  0.       1.27012]
gripper0_right_gripper                   id= 12  pos=[-0.20296  0.       1.27012]
gripper0_eef                             id= 13  pos=[-0.20846  0.       1.17328]
gripper0_leftfinger                      id= 14  pos=[-0.20591 -0.03872  1.21781]
gripper0_finger_joint1_tip               id= 15  pos=[-0.20909 -0.04722  1.1619 ]
gripper0_rightfinger                     id= 16  pos=[-0.20595  0.03872  1.21781]
gripper0_finger_joint2_tip               id= 17  pos=[-0.20914  0.04722  1.1619 ]
mount0_base                              id= 18  pos=[-0.66   0.     0.922]
mount0_controller_box                    id= 19  pos=[-0.66   0.     0.922]
mount0_pedestal_feet                     id= 20  pos=[-0.66   0.     0.922]
mount0_torso                             id= 21  pos=[-0.66   0.     0.922]
mount0_pedestal                          id= 22  pos=[-0.66   0.     0.922]
akita_black_bowl_1_main                  id= 23  pos=[-0.05401  0.21364  0.8984 ]
akita_black_bowl_2_main                  id= 24  pos=[-0.16721  0.31684  0.8984 ]
cookies_1_main                           id= 25  pos=[0.06141 0.04154 0.90937]
glazed_rim_porcelain_ramekin_1_main      id= 26  pos=[-0.20901  0.2124   0.89934]
plate_1_main                             id= 27  pos=[0.06929 0.19885 0.9025 ]
wooden_cabinet_1_main                    id= 28  pos=[ 0.02006 -0.2626   0.905  ]
wooden_cabinet_1_base                    id= 29  pos=[ 0.02006 -0.2626   0.905  ]
wooden_cabinet_1_cabinet_top             id= 30  pos=[ 0.02006 -0.2626   0.905  ]
wooden_cabinet_1_cabinet_middle          id= 31  pos=[ 0.02006 -0.2626   0.905  ]
wooden_cabinet_1_cabinet_bottom          id= 32  pos=[ 0.02006 -0.2626   0.905  ]
flat_stove_1_main                        id= 33  pos=[-0.40073 -0.14792  0.905  ]
flat_stove_1_base                        id= 34  pos=[-0.40073 -0.14792  0.905  ]
flat_stove_1_burner                      id= 35  pos=[-0.25073 -0.14792  0.905  ]
flat_stove_1_burner_plate                id= 36  pos=[-0.25073 -0.14792  0.905  ]
flat_stove_1_button                      id= 37  pos=[-0.40073 -0.14792  0.905  ]
```

## LIBERO objects_dict (movable objects)

```
akita_black_bowl_1             body_id=23  root_body=akita_black_bowl_1_main
akita_black_bowl_2             body_id=24  root_body=akita_black_bowl_2_main
cookies_1                      body_id=25  root_body=cookies_1_main
glazed_rim_porcelain_ramekin_1 body_id=26  root_body=glazed_rim_porcelain_ramekin_1_main
plate_1                        body_id=27  root_body=plate_1_main
```

## LIBERO fixtures_dict (fixed objects)

```
wooden_cabinet_1               body_id=28  root_body=wooden_cabinet_1_main
flat_stove_1                   body_id=33  root_body=flat_stove_1_main
```

## obj_of_interest (from BDDL)

```
['akita_black_bowl_1', 'plate_1']
```

For task 0 ("pick up the black bowl between the plate and the ramekin and place
it on the plate"), the target object is `akita_black_bowl_1` and the goal
destination object is `plate_1`.

## Gripper details

```
robot type:  robosuite.robots.single_arm.SingleArm
robot name:  MountedPanda
gripper:     robosuite.models.grippers.panda_gripper.PandaGripper
joints:      ['gripper0_finger_joint1', 'gripper0_finger_joint2']
```

## Key findings for state_fn

1. **EE position:** `raw_obs["robot0_eef_pos"]` — (3,) float64, world frame, metres. **Verified.**
2. **Gripper width:** `raw_obs["robot0_gripper_qpos"][0] - raw_obs["robot0_gripper_qpos"][1]` = distance between fingers in metres. Open ≈ 0.08 m, closed ≈ 0 m. **Verified.**
3. **Object positions:** Available in two ways:
   - `raw_obs["{name}_pos"]` — directly from robosuite observables. **Verified.**
   - `sim.data.body_xpos[env.env.obj_body_id[name]]` — from MuJoCo body positions. **Verified.**
   - Using raw_obs is simpler and doesn't require reaching into the sim.
4. **Movable objects:** `env.env.objects_dict.keys()` — **Verified.**
5. **Target object:** `env.env.obj_of_interest[0]` — first entry is the manipulated object. **Verified.**
6. **Goal object:** `env.env.obj_of_interest[1]` (for place tasks) — the destination. **Verified.**
7. **Info dict:** Empty after `step()`. Success must be checked via `env.check_success()`.
8. **Platform:** Runs on macOS with `MUJOCO_GL=cgl`. Linux-only claim was wrong.
