# Third-Party Notices

This repository includes or references third-party assets and software. Unless
explicitly stated otherwise, the BeTTER source code in this repository is
licensed under the repository's main MIT License.

## GenManip Franka + Robotiq 2F-85 Asset

Included files:

- `assets/robots/franka_robotiq/robot_mimic_flatten.usd`
- `assets/robots/franka_robotiq/robot_mimic_camera.usda`

Source:

- Derived from the GenManip Franka + Robotiq 2F-85 robot asset distribution
  (`GenManip-Robot-FrankaRoboTiq-Assets`), flattened into a self-contained USD
  with a wrist-mounted `realsense_teleop` camera wrapper layer.

Important note:

- This third-party robot USD asset is not covered by the BeTTER MIT License.
  Users should review the upstream GenManip asset terms before redistributing
  or using this asset outside research evaluation.

## Franka / Robotiq Names and Assets

The robot embodiment refers to Franka Emika Panda and Robotiq 2F-85 components.
Those names may be trademarks of their respective owners. This repository does
not grant trademark rights.

## DuoduoCLIP

Included path:

- `third_party/DuoduoCLIP/`

Source:

- Upstream project: `https://github.com/3dlg-hcvc/DuoduoCLIP`

Important note:

- The vendored DuoduoCLIP code is included as third-party software and is not
  covered by the BeTTER MIT License.
- The vendored upstream tree does not include a top-level license file in this
  release snapshot. Users should review the upstream project and any referenced
  model/data licenses before redistributing or using this component.
- `third_party/DuoduoCLIP/open_clip_mod/` contains its own MIT license file.
