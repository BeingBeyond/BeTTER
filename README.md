# BeTTER: Diagnose the Illusion of Embodied Reasoning in Vision-Language-Action Models

[![ECCV 2026](https://img.shields.io/badge/ECCV%202026-Camera%20Ready-0066cc.svg)](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/10194.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2604.18000-b31b1b.svg)](https://arxiv.org/abs/2604.18000)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://research.beingbeyond.com/better)
[![HF Assets](https://img.shields.io/badge/HuggingFace-Assets%20%26%20Demos-ffcc00.svg)](https://huggingface.co/datasets/Seaman05/BeTTER-assets)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **BeTTER: Diagnose the Illusion of Embodied Reasoning in Vision-Language-Action Models**  
> Haiweng Xu, Sipeng Zheng, Hao Luo, Wanpeng Zhang, Zongqing Lu  
> *ECCV 2026 — Peking University, BeingBeyond*

Official code, diagnostic case-study suite, and evaluation runtime for **BeTTER**. By pairing in-domain Training Variations (`TV-*`) with targeted causal-intervention Evaluation Variations (`EV-*`) under kinematic isolation in Isaac Sim, BeTTER exposes whether Vision-Language-Action (VLA) policies genuinely reason or rely on superficial sensorimotor shortcuts.

<p align="center">
  <img src="docs/static/images/teaser.png" alt="BeTTER Teaser" width="100%">
</p>

## Diagnostic Case Studies & Representative Failure Demos

The released diagnostic suite covers all four empirical findings in Section 4 of the paper across 3 tasks and 23 variations (`13 TV` + `10 EV`):

<table>
  <tr>
    <td align="center" width="25%">
      <img src="docs/static/demos/finding1_morning_coffee.gif" width="100%" alt="Finding 1: Preparing Morning Coffee"/><br/>
      <b>Finding 1: Lexical–Kinematic Shortcut</b><br/>
      <sub><i>"Prepare coffee with blue mug"</i> (<code>EV-04</code>) — ignores the blue mug on the bottom shelf and picks the red mug on top.</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/static/demos/finding2_fast_food_composition.gif" width="100%" alt="Finding 2: Subgoal Composition Failure"/><br/>
      <b>Finding 2: Behavioral Inertia</b><br/>
      <sub><i>"Pack a fries and a soda"</i> (<code>EV-02</code>) — falls back to the trained burger + soda routine instead of recomposing.</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/static/demos/finding3_fast_food_state_tracking.gif" width="100%" alt="Finding 3: Causal State Tracking Failure"/><br/>
      <b>Finding 3: State-Tracking Failure</b><br/>
      <sub><i>"Pack a burger, fries, and a soda"</i> (<code>EV-01</code>) — loses track of progress and packs two cartons of fries.</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/static/demos/finding4_fruit_lunch_semantic.gif" width="100%" alt="Finding 4: Semantic Grounding Collapse"/><br/>
      <b>Finding 4: Semantic Collapse</b><br/>
      <sub><i>"Pack a fruit lunch"</i> (<code>EV-03</code>) — mistakes a visually similar red block distractor for an apple.</sub>
    </td>
  </tr>
</table>

| Paper Finding | Diagnosed Failure Mode | Task Directory | Training (`TV`) vs. Causal Intervention (`EV`) |
| :--- | :--- | :--- | :--- |
| **Finding 1** (§4.1) | Lexical-kinematic shortcuts & spatial–semantic binding failure | [`constrained_positioning/Preparing_Morning_Coffee`](assets/tasks/constrained_positioning/Preparing_Morning_Coffee) | `TV-01..02` pair color prompts with Layout 1 (blue top, red bottom) and `TV-03..04` pair spatial prompts with Layout 2 (red top, blue bottom); `EV-01..04` recombine opposite prompt types and layouts. |
| **Finding 2** (§4.2) | Subgoal composition failure & behavioral inertia | [`loose_packing/Packing_a_Fast_Food_Order`](assets/tasks/loose_packing/Packing_a_Fast_Food_Order) | Trained on `TV-04` (*burger + fries*, $A \to B$) and `TV-05` (*burger + soda*, $A \to C$); tested zero-shot on `EV-02` (*fries + soda*, $B \to C$) with burgers still present on the tray. |
| **Finding 3** (§4.3) | Causal state-tracking failure over identical instances | [`loose_packing/Packing_a_Fast_Food_Order`](assets/tasks/loose_packing/Packing_a_Fast_Food_Order) | `TV-01..03` train multi-item packing with exact-count predicates (`exactly 1` per requested food category); `EV-01` alters the initial burger count to probe progress tracking. |
| **Finding 4** (§4.4) | Fine-grained semantic grounding collapse | [`loose_packing/Packing_a_Fruit_Lunch`](assets/tasks/loose_packing/Packing_a_Fruit_Lunch) | `TV-01..04` pack fruits into the lunchbox; `EV-01..02` shift spatial layouts, `EV-03` replaces the target apple with a visually similar `red_block` distractor, and `EV-04` substitutes a novel fruit (`pear`). |

## Assets & Demonstrations (Hugging Face)

Large binary assets and ready-to-train demonstration datasets are hosted on Hugging Face: **[Seaman05/BeTTER-assets](https://huggingface.co/datasets/Seaman05/BeTTER-assets)**.

| Bundle | Required? | Description & Target Path |
| :--- | :--- | :--- |
| `objects_registry.tar` | **Required** | Canonicalized USD assets, metadata, and 336 textures for the 3 core diagnostic tasks (~354 MB). Unpack with `tar -xf objects_registry.tar -C assets/objects/` (extracts `assets/objects/registry/`). |
| `scenes.tar` | **Required** *(unless using `--no-background`)* | InfiniGen dining-room background scenes (`dining_room_hq_*`, `base_export_scene`) and `registry.v2.json` (~9.2 GB). Unpack with `tar -xf scenes.tar -C assets/` (extracts `assets/scenes/backgrounds/`). |
| `demos/*.tar` | **Recommended for reproduction** | Ready-to-train **LeRobot v2.0** `human-50` demonstrations for the 3 core tasks (`Preparing_Morning_Coffee.tar`, `Packing_a_Fast_Food_Order.tar`, `Packing_a_Fruit_Lunch.tar`; 50 episodes/task, 4 camera views @ 224×224, 15 Hz control, ~2.2 GB total). Unpack into any local directory (e.g., `tar -xf <Task>.tar -C demos/`). |
| `duoduoclip_dataset.tar` | *Optional* | Precomputed Objaverse embeddings, only needed when running the open-vocabulary asset retrieval server. |

All asset bundles unpack with relative paths (or can be symlinked into `assets/`).

**Demonstration Schema Notes (`demos/*.tar`):**
- **Observations**: 4 RGB video streams (`image` [front], `left_shoulder_image`, `right_shoulder_image`, `wrist_image` at `224×224`) and 4 proprioceptive state fields (`joint_pos [7]`, `joint_vel [7]`, `eef_pose [7]` as `[x, y, z, qw, qx, qy, qz]`, `gripper_width [1]` as `q0 + q1`). Policies can use all 22D or omit `joint_vel` for 15D.
- **Actions**: 7D `[dx, dy, dz, drx, dry, drz, gripper]` recorded at **15 Hz**, where `action[:6]` is the end-effector local-frame (body-frame) target-pose delta (meters, axis-angle radians) and `action[6]` is the binary gripper command (`> 0.5` closes, `<= 0.5` opens).
- **Variation Instructions**: `meta/tasks.jsonl` holds the task-level identifier; variation-specific language prompts (e.g., *"Prepare coffee with top mug"*) are stored per-frame in the parquet `language_instruction` column.

## Installation

### System Requirements

- **OS**: Linux
- **GPU**: NVIDIA RTX GPU with hardware RT Cores (e.g., RTX 30/40/50 series or L40S; required for Isaac Sim RTX rendering)
- **Python**: **3.11**
- **Isaac Sim**: **5.0.0**
- **Display**: **Headless execution is fully supported** for policy evaluation and rollout rendering (a physical display is only needed if you launch the interactive GUI editors or keyboard teleoperation).

### Setup

```bash
conda create -n better python=3.11
conda activate better

pip install isaacsim[all,extscache]==5.0.0 --extra-index-url https://pypi.nvidia.com
pip install -e .
pip install -r requirements.txt
```

## Evaluation & Replay

### 1. Verify Task & Variation Resolution (No Isaac Sim Required)

Dry-run any task to inspect variation instructions, active objects, asset bindings, and compiled success/fail predicates before starting Isaac Sim:

```bash
python tools/eval/evaluate_policy.py \
  --task-dir assets/tasks/constrained_positioning/Preparing_Morning_Coffee \
  --variations all \
  --num-episodes 5 \
  --dry-run
```

### 2. Evaluate a VLA Policy (Headless-First)

Use [`tools/eval/evaluate_policy.py`](tools/eval/evaluate_policy.py) to run closed-loop `TV` vs. `EV` rollouts with deterministic episode seeds. The evaluator is decoupled from specific model dependencies and supports either a remote HTTP policy server (`--policy-url`) or a local Python `BasePolicy` class (`--policy-spec`):

```bash
python tools/eval/evaluate_policy.py \
  --task-dir assets/tasks/constrained_positioning/Preparing_Morning_Coffee \
  --variations TV-01,TV-02,EV-01,EV-02,EV-03,EV-04 \
  --num-episodes 20 \
  --policy-url http://127.0.0.1:8000 \
  --output-dir outputs/eval
```

See the full protocol, HTTP `/act` payload schema, and `summary.json` format in [Policy Evaluation README](tools/eval/README.md).

### 3. Render Recorded Rollouts to Multi-View Video

Pass `--save-rollouts` during evaluation (or pass any compatible state log `.pkl`) and export synchronized multi-camera MP4 videos with [`tools/render/render_episode.py`](tools/render/render_episode.py):

```bash
python tools/render/render_episode.py \
  --record-path outputs/eval/Preparing_Morning_Coffee/rollouts/EV-01/episode_000_seed1234.pkl \
  --output-dir outputs/renders/Preparing_Morning_Coffee/EV-01/episode_000 \
  --cameras all
```

See [Rendering README](tools/render/README.md) for camera presets and replay options.

## Authoring New Tasks & Variations

This repository also includes the authoring templates, interactive Isaac Sim utilities, asset retrieval backend, and keyboard teleoperation scripts originally built during dataset construction:

| Component | Path | Purpose |
| :--- | :--- | :--- |
| **Constraint Templates** | [`assets/task_templates/`](assets/task_templates/) | 9 physical constraint templates (`loose_packing`, `constrained_positioning`, `recursive_stacking`, `precision_insertion`, etc.). |
| **Isaac Sim GUI Editors** | [`src/isaac_sim/extensions/`](src/isaac_sim/extensions/) | Interactive plugins for authoring tasks, curating USD assets, and editing variations ([Task Editor](src/isaac_sim/extensions/task_editor/README.md), [Assets Editor](src/isaac_sim/extensions/assets_editor/README.md), [Variation Editor](src/isaac_sim/extensions/variation_editor/README.md)); requires a headed display. |
| **Asset Retrieval Server** | [`services/retrieval_server/`](services/retrieval_server/README.md) | FastAPI + DuoduoCLIP backend for open-vocabulary Objaverse mesh retrieval; requires `duoduoclip_dataset.tar` and the upstream checkpoint. |
| **Keyboard Teleoperation** | [`tools/teleop/`](tools/teleop/README.md) | Franka + Robotiq keyboard SE(3) teleoperation script for collecting new state-log demonstrations. |

**Agent-Friendly YAML Authoring:** Because every task and variation is stored in plain declarative YAML (`task.yaml`, `object_universe.yaml`, `asset_bindings.yaml`, `base_variation.yaml`, and `variations/*.yaml` supporting `extends: BASE`, group overrides, `pose_overrides`, and `policy_overrides`), you do not need to rely on the GUI editors above to construct new causal interventions. With modern coding agents, you can simply point an agent at an existing task folder and [`assets/task_templates/`](assets/task_templates/) to inspect, modify, or generate new `EV-*` variations directly—and verify them immediately with `tools/eval/evaluate_policy.py --dry-run`.

## License

The BeTTER source code is released under the MIT License; see [LICENSE](LICENSE).

Some included files are third-party assets or vendored software not covered by the BeTTER MIT License (including the GenManip-derived Franka + Robotiq USD asset and vendored DuoduoCLIP code). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete license boundaries.

## Citation

If you find BeTTER useful in your research, please cite:

```bibtex
@inproceedings{xu2026better,
  title={BeTTER: Diagnose the Illusion of Embodied Reasoning in Vision-Language-Action Models},
  author={Xu, Haiweng and Zheng, Sipeng and Luo, Hao and Zhang, Wanpeng and Lu, Zongqing},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

## Acknowledgements

We thank the open-source community, especially the developers of [Objaverse](https://objaverse.allenai.org/), [MimicGen](https://mimicgen.github.io/), [LeRobot](https://github.com/huggingface/lerobot), and [InfiniGen](https://github.com/princeton-vl/infinigen), whose tools and assets supported this project.
