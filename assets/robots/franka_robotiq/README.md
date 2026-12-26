# Franka + Robotiq 2F-85 Robot Asset

This directory contains the Franka Emika Panda + Robotiq 2F-85 embodiment asset
used to collect the paper's `human-50` demonstrations and run the diagnostic
evaluations in BeTTER.

## Runtime Asset

- `robot_mimic_camera.usda` (referencing self-contained `robot_mimic_flatten.usd`)
  - Source: GenManip Franka + Robotiq 2F-85 asset (`GenManip-Robot-FrankaRoboTiq-Assets`)
  - Role: Isaac Sim runtime robot asset.
  - Notes: `robot_mimic_camera.usda` mounts the wrist camera prim
    (`arm/panda_link7/camera_mount/camera/realsense_teleop`) directly on
    `panda_link7`, matching the `wrist_image` view recorded in the released
    LeRobot demonstrations.

## Planner Asset

- `franka_robotiq_planner.urdf`
  - Role: kinematics description used to resolve the semantic `robotiq_tcp`
    frame from the runtime Robotiq `base_link` prim.

## Default Runtime Control

The corresponding embodiment registry entry (`configs/embodiments/registry.v1.json`) uses:

- controller profile: `better_franka_robotiq_high_pd` (configured with the native USD PD gains matching the paper's demonstrations and VLA evaluations; `better_franka_robotiq_low_effort_gripper` is also retained in `controller_profiles.v1.json`)
- gravity compensation policy: `disable_robot_gravity=false`
- active gripper joints: `["finger_joint", "right_outer_knuckle_joint"]`
- open targets: `[0.0, 0.0]`
- close targets: `[0.8, 0.8]`

## Licensing

The top-level BeTTER source code is released under the MIT License. The
included GenManip-derived Franka + Robotiq USD asset is third-party content;
see the repository-level `THIRD_PARTY_NOTICES.md` for attribution and license
boundaries.
