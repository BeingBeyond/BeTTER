# Policy Evaluation

`tools/eval/evaluate_policy.py` is the headless-first closed-loop evaluation
entrypoint for diagnosing VLA policies across BeTTER's Training Variations
(`TV-*`) and Evaluation Variations (`EV-*`).

It is intentionally decoupled from any specific VLA framework (`pi-0.5`,
`GR00T`, `OpenVLA`, etc.): you can evaluate either a **remote HTTP policy
server** (`--policy-url`) or a **local Python policy class** (`--policy-spec`).

## 1. Dry-Run Verification (No Isaac Sim Required)

Before starting Isaac Sim, you can verify task resolution, instructions,
object bindings, and compiled success/fail predicates with `--dry-run`:

```bash
python tools/eval/evaluate_policy.py \
  --task-dir assets/tasks/constrained_positioning/Preparing_Morning_Coffee \
  --variations all \
  --num-episodes 5 \
  --dry-run
```

## 2. Evaluate a Remote VLA Policy Server (Recommended)

Because VLA models often run in separate Python/PyTorch environments from
Isaac Sim 5.0.0, the cleanest integration is to expose a tiny HTTP endpoint
accepting `POST /act` (and optional `POST /reset`):

```bash
python tools/eval/evaluate_policy.py \
  --task-dir assets/tasks/constrained_positioning/Preparing_Morning_Coffee \
  --variations TV-01,TV-02,EV-01,EV-02,EV-03,EV-04 \
  --num-episodes 20 \
  --policy-url http://127.0.0.1:8000 \
  --action-mode delta_eef \
  --output-dir outputs/eval
```

### HTTP `/act` Request & Response Schema

Request JSON sent at each control step (15 Hz physical execution by default: 8 substeps at 120 Hz physics, matching the paper demonstrations and VLA evaluations):

```json
{
  "step_index": 0,
  "task_id": "Preparing_Morning_Coffee",
  "variation_id": "EV-01",
  "instruction": "Prepare coffee with top mug",
  "joint_pos": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
  "joint_vel": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "eef_pose": [0.3, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0],
  "gripper_width": 0.08,
  "images": {
    "front_camera": "<base64-encoded PNG>",
    "left_shoulder_camera": "<base64-encoded PNG>",
    "wrist_camera": "<base64-encoded PNG>"
  }
}
```

Expected response JSON:

```json
{
  "action": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}
```

- **State fields**: `joint_pos` (7D arm joint positions in rad), `joint_vel` (7D arm joint velocities in rad/s), `eef_pose` (7D `[x, y, z, qw, qx, qy, qz]` in world frame), and `gripper_width` (scalar sum `q0 + q1` of the two active Robotiq joints, matching `demos/*.tar`). Policies can consume all 22D (`π0.5`) or omit `joint_vel` for 15D (`GR00T N1.6`, `BeingH`).
- `--action-mode delta_eef` (default): 7D array `[dx, dy, dz, drx, dry, drz, gripper]` representing the **EEF-local (body-frame) target-pose delta** in meters and axis-angle radians, where `gripper > 0.5` closes and `<= 0.5` opens (directly matching the released LeRobot `demos/*.tar` and the paper's `BeingH` / `π0.5` / `GR00T N1.6` action space). Executed via Markovian `NullSpaceIKController` (`tools/eval/ik_controller.py`; pass `--no-nullspace` to disable posture regularization or `--action-frame world` for world-frame deltas).
- `--action-mode joint_pos`: 8D array `[q0..q6, gripper]`.
- `--max-steps`: defaults to `1000` (matching the paper's multi-step horizon for `Preparing_Morning_Coffee`, `Packing_a_Fast_Food_Order`, and `Packing_a_Fruit_Lunch`).

## 3. Evaluate a Local Python Policy

Implement a subclass of `BasePolicy` (see `tools/eval/policy_interface.py`)
and pass its import path via `--policy-spec`:

```bash
python tools/eval/evaluate_policy.py \
  --task-dir assets/tasks/loose_packing/Packing_a_Fast_Food_Order \
  --variations eval \
  --num-episodes 10 \
  --policy-spec my_pkg.my_policy:MyVLAPolicy
```

## 4. Outputs and Rollout Inspection

Results are written to `<output-dir>/<task_id>/summary.json`, containing
per-variation `success_rate`, `fail_rate` (distractor/constraint violation),
`timeout_rate`, and aggregate `mean_tv_success_rate` vs. `mean_ev_success_rate`.

Pass `--save-rollouts` to record `.pkl` state logs under
`<output-dir>/<task_id>/rollouts/<variation_id>/`, which can be rendered to
multi-view MP4 videos with `tools/render/render_episode.py`.
