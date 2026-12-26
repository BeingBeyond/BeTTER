#!/usr/bin/env python3
"""Headless-first closed-loop policy evaluation entrypoint for BeTTER diagnostic tasks.

Evaluates a local Python policy (--policy-spec), a remote HTTP VLA server
(--policy-url), or a zero-action smoke baseline across Training Variations (TV)
and Evaluation Variations (EV) with deterministic episode seeds.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import traceback
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scene.episode_conditions import (
    build_episode_condition_evaluator,
    build_episode_condition_expressions,
    evaluate_episode_conditions,
)
from src.task.conditions.schema import RelationThresholds
from src.task.evaluation import TaskEvaluatorConfig
from src.task.specs import ResolvedBackgroundSpec, load_task_spec, resolve_episode
from tools.eval.ik_controller import (
    NullSpaceIKController,
    align_base_link_quat_to_demo_frame,
    wxyz_to_xyzw,
)
from tools.eval.policy_interface import (
    BasePolicy,
    EvalObservation,
    HttpPolicyClient,
    ZeroPolicy,
    load_policy_from_spec,
)

DEFAULT_TASK_DIR = REPO_ROOT / "assets" / "tasks" / "constrained_positioning" / "Preparing_Morning_Coffee"
DEFAULT_ASSET_REGISTRY_ROOT = REPO_ROOT / "assets" / "objects" / "registry"
DEFAULT_BACKGROUND_REGISTRY = REPO_ROOT / "assets" / "scenes" / "backgrounds" / "registry.v2.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "eval"
EMBODIMENT_REGISTRY_PATH = REPO_ROOT / "configs" / "embodiments" / "registry.v1.json"
CONTROLLER_PROFILES_PATH = REPO_ROOT / "configs" / "embodiments" / "controller_profiles.v1.json"
DEFAULT_ROBOT_POSITION = (-0.05, 0.0, -0.1)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    parser.add_argument("--asset-registry-root", type=Path, default=DEFAULT_ASSET_REGISTRY_ROOT)
    parser.add_argument(
        "--variations",
        default="all",
        help="Comma-separated variation IDs (e.g. TV-01,EV-01), or 'all', 'train', or 'eval'.",
    )
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--episode-seed", type=int, default=1234)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--warmup-frames", type=int, default=60)
    parser.add_argument(
        "--policy-url",
        default=None,
        help="Remote HTTP policy server URL (POST /act, optional /reset).",
    )
    parser.add_argument(
        "--policy-spec",
        default=None,
        help="Local Python policy factory in 'module.path:ClassName' format.",
    )
    parser.add_argument(
        "--action-mode",
        choices=("delta_eef", "joint_pos"),
        default="delta_eef",
        help=(
            "Interpret policy output as 7D EEF-local target-pose delta [dx, dy, dz, drx, dry, drz, gripper] "
            "(meters, axis-angle radians; gripper > 0.5 closes, <= 0.5 opens — matches released demos and paper VLA checkpoints), "
            "or 8D direct joint targets [q0..q6, gripper]."
        ),
    )
    parser.add_argument(
        "--action-frame",
        choices=("local", "world"),
        default="local",
        help="Coordinate frame for delta_eef actions (default: local EEF body frame, matching paper v5).",
    )
    parser.add_argument(
        "--no-nullspace",
        action="store_true",
        help="Disable NullSpaceIKController rest-pose regularization (set null_space_gain=0).",
    )
    parser.add_argument("--ik-damping", type=float, default=0.01, help="DLS damping for NullSpaceIKController.")
    parser.add_argument(
        "--cameras",
        default="front_camera,left_shoulder_camera,wrist_camera",
        help=(
            "Comma-separated camera names to render for policy observations "
            "(front_camera, left_shoulder_camera, right_shoulder_camera, wrist_camera), or 'none'."
        ),
    )
    parser.add_argument("--camera-size", type=int, default=224, help="Square camera observation resolution.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--save-rollouts", action="store_true", help="Save .pkl state logs compatible with tools/render.")
    parser.add_argument("--gui", action="store_true", help="Launch Isaac Sim with a GUI window (default: headless).")
    parser.add_argument("--load-background", dest="load_background", action="store_true", default=True)
    parser.add_argument("--no-background", dest="load_background", action="store_false")
    parser.add_argument("--background-registry", type=Path, default=DEFAULT_BACKGROUND_REGISTRY)
    parser.add_argument("--background-scene-id", default=None)
    parser.add_argument("--robot-position", type=float, nargs=3, default=DEFAULT_ROBOT_POSITION)
    parser.add_argument("--embodiment-id", default="franka_robotiq")
    parser.add_argument("--controller-profile-id", default=None)
    parser.add_argument("--physics-dt", type=float, default=1.0 / 120.0)
    parser.add_argument(
        "--control-dt",
        type=float,
        default=1.0 / 15.0,
        help="Control period in seconds (default: 1/15 s = 8 physics substeps at 120 Hz, matching paper demos & eval).",
    )
    parser.add_argument("--goal-consecutive-steps", type=int, default=15)
    parser.add_argument("--fail-consecutive-steps", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="Resolve episodes and validate assets without starting Isaac Sim.")
    return parser.parse_args(argv)


def _select_variations(task_spec, selector: str) -> list[str]:
    token = selector.strip()
    all_vids = sorted(task_spec.variations.keys())
    if token.lower() == "all":
        return all_vids
    if token.lower() == "train":
        return [v for v in all_vids if v.startswith("TV-")]
    if token.lower() == "eval":
        return [v for v in all_vids if v.startswith("EV-")]
    chosen = [item.strip() for item in token.split(",") if item.strip()]
    missing = [v for v in chosen if v not in task_spec.variations and v != task_spec.base_variation.variation_id]
    if missing:
        raise ValueError(f"Unknown variation IDs for {task_spec.task_id}: {missing}. Available: {all_vids}")
    return chosen


def _build_policy(args: argparse.Namespace) -> BasePolicy:
    if args.policy_url and args.policy_spec:
        raise ValueError("Specify at most one of --policy-url or --policy-spec.")
    if args.policy_url:
        return HttpPolicyClient(args.policy_url)
    if args.policy_spec:
        return load_policy_from_spec(args.policy_spec)
    return ZeroPolicy(action_dim=7 if args.action_mode == "delta_eef" else 8)


def _resolve_background(args: argparse.Namespace) -> ResolvedBackgroundSpec | None:
    if not args.load_background:
        return None
    reg_path = args.background_registry.expanduser().resolve()
    if not reg_path.exists():
        return None
    scene_id = args.background_scene_id
    if not scene_id:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        scene_id = data.get("default_scene_id")
    if not scene_id:
        return None
    return ResolvedBackgroundSpec(
        scene_id=str(scene_id),
        registry_path=str(reg_path),
        prim_path="/World/Background",
    )


def _run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    task_dir = args.task_dir.expanduser().resolve()
    asset_registry_root = args.asset_registry_root.expanduser().resolve()
    task_spec = load_task_spec(task_dir)
    variation_ids = _select_variations(task_spec, args.variations)
    background = _resolve_background(args)

    plan: dict[str, Any] = {
        "mode": "dry_run",
        "task_id": task_spec.task_id,
        "template_type": task_spec.template_type,
        "task_dir": str(task_dir),
        "num_episodes_per_variation": int(args.num_episodes),
        "variations": {},
    }
    for vid in variation_ids:
        seeds = [int(args.episode_seed) + i for i in range(int(args.num_episodes))]
        first_ep = resolve_episode(
            task_spec,
            vid,
            asset_registry_root=asset_registry_root,
            episode_seed=seeds[0],
            background=background,
        )
        missing_usds = [
            obj.asset.asset_path
            for obj in first_ep.objects.values()
            if not Path(obj.asset.asset_path).exists()
        ]
        if missing_usds:
            raise FileNotFoundError(
                f"Missing object USD assets for {task_spec.task_id}/{vid}: {missing_usds[:3]}"
            )
        expr = build_episode_condition_expressions(first_ep, task_dir=task_dir)
        plan["variations"][vid] = {
            "instruction": first_ep.instruction,
            "active_object_count": len(first_ep.objects),
            "goal_condition_count": len((expr.goal_expression or {}).get("conditions", [])),
            "fail_condition_count": len((expr.fail_expression or {}).get("conditions", [])),
            "seeds": seeds,
        }
    return plan


def _summarize(task_id: str, variation_results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary_by_var: dict[str, Any] = {}
    for vid, episodes in variation_results.items():
        n = max(len(episodes), 1)
        n_success = sum(1 for e in episodes if e["success"])
        n_fail = sum(1 for e in episodes if e["failed"])
        n_timeout = sum(1 for e in episodes if not e["success"] and not e["failed"])
        summary_by_var[vid] = {
            "episodes": len(episodes),
            "success_count": n_success,
            "fail_count": n_fail,
            "timeout_count": n_timeout,
            "success_rate": round(n_success / n, 4),
            "fail_rate": round(n_fail / n, 4),
            "timeout_rate": round(n_timeout / n, 4),
            "episode_results": episodes,
        }
    tv_rates = [v["success_rate"] for k, v in summary_by_var.items() if k.startswith("TV-")]
    ev_rates = [v["success_rate"] for k, v in summary_by_var.items() if k.startswith("EV-")]
    return {
        "task_id": task_id,
        "mean_tv_success_rate": round(float(np.mean(tv_rates)), 4) if tv_rates else None,
        "mean_ev_success_rate": round(float(np.mean(ev_rates)), 4) if ev_rates else None,
        "variations": summary_by_var,
    }


def _run_isaac_eval(args: argparse.Namespace) -> dict[str, Any]:
    from isaacsim import SimulationApp

    launch_config: dict[str, Any] = {"headless": not bool(args.gui)}
    if bool(args.gui):
        launch_config.update({"hide_ui": False, "renderer": "RaytracedLighting"})
    simulation_app = SimulationApp(launch_config)

    try:
        import omni.usd
        from pxr import PhysxSchema
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.sensors.camera import Camera

        from src.scene.episode_runtime import (
            EpisodeRuntimeLoadConfig,
            load_resolved_episode_into_stage,
            restore_episode_object_poses,
        )
        from src.scene.recording import (
            EpisodeStateSnapshotter,
            PickleEpisodeStateLogger,
            RobotStateSnapshotter,
        )
        from src.scene.robots import (
            FrankaRobotiqFrameResolver,
            apply_embodiment_runtime_control,
            create_robot,
            load_registry,
            resolve_embodiment_paths,
            resolve_runtime_control,
        )
        from src.scene.robots.runtime_control import _require_articulation
        from tools.render.render_episode import CAMERA_PRESETS, WRIST_CAMERA_PRESET
        from tools.teleop.franka_robotiq_keyboard_pd_jog import (
            _apply_ready_pose,
            _find_articulation_root_path,
            _gripper_targets_from_legacy_action,
            _physics_steps_per_control,
        )
        from tools.teleop.franka_robotiq_task_teleop import (
            _add_local_ground_plane,
            _add_local_lighting,
            _set_reference_prim_position,
        )

        def _clear_prim_subtree(usd_stage: Any, prim_path: str) -> None:
            prim = usd_stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                usd_stage.RemovePrim(prim_path)

        task_dir = args.task_dir.expanduser().resolve()
        asset_registry_root = args.asset_registry_root.expanduser().resolve()
        task_spec = load_task_spec(task_dir)
        variation_ids = _select_variations(task_spec, args.variations)
        background = _resolve_background(args)
        policy = _build_policy(args)

        physics_steps_per_control = _physics_steps_per_control(
            physics_dt=float(args.physics_dt),
            control_dt=float(args.control_dt),
        )
        # Keep rendering_dt == physics_dt so each world.step(render=True) advances
        # exactly 1 physics substep (avoiding extra substeps on the final render call).
        world = World(
            stage_units_in_meters=1.0,
            physics_dt=float(args.physics_dt),
            rendering_dt=float(args.physics_dt),
        )
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("USD stage unavailable after SimulationApp startup.")

        physx_scene = PhysxSchema.PhysxSceneAPI.Get(stage, "/physicsScene")
        if physx_scene:
            physx_scene.GetEnableGPUDynamicsAttr().Set(False)
            physx_scene.GetEnableStabilizationAttr().Set(True)
            physx_scene.GetEnableCCDAttr().Set(True)
            physx_scene.GetSolverTypeAttr().Set("TGS")

        if background is None:
            _add_local_ground_plane(stage)
            _add_local_lighting(stage)
        else:
            first_ep = resolve_episode(
                task_spec,
                variation_ids[0],
                asset_registry_root=asset_registry_root,
                episode_seed=int(args.episode_seed),
                background=background,
            )
            load_resolved_episode_into_stage(
                stage,
                first_ep,
                config=EpisodeRuntimeLoadConfig(
                    load_background=True,
                    load_objects=False,
                    restore_object_poses=False,
                    capture_light_baseline=False,
                    require_background_registry=True,
                ),
            )

        registry = load_registry(EMBODIMENT_REGISTRY_PATH)
        embodiment = registry.get_embodiment(str(args.embodiment_id))
        runtime_control = resolve_runtime_control(embodiment, controller_profile_id=args.controller_profile_id)
        runtime_embodiment = replace(embodiment, runtime_control=runtime_control)
        robot_usd_path = resolve_embodiment_paths(registry, embodiment)["runtime_asset_path"]

        reference_prim_path = "/World/BeTTERFrankaRobotiq"
        add_reference_to_stage(str(robot_usd_path), prim_path=reference_prim_path)
        _set_reference_prim_position(stage, reference_prim_path, args.robot_position)
        articulation_root_path = _find_articulation_root_path(reference_prim_path)
        robot = create_robot(
            instance_id="franka_robotiq_eval",
            prim_path=articulation_root_path,
            embodiment=runtime_embodiment,
        )
        robot.set_world_pose(position=np.asarray(args.robot_position, dtype=np.float32))

        camera_names = (
            []
            if str(args.cameras).strip().lower() == "none"
            else [c.strip() for c in str(args.cameras).split(",") if c.strip()]
        )
        cameras: dict[str, Camera] = {}
        for cam_name in camera_names:
            if cam_name == "wrist_camera":
                wrist_prim_path = (
                    f"{reference_prim_path.rstrip('/')}/{WRIST_CAMERA_PRESET['relative_prim_path']}"
                )
                cam = Camera(
                    prim_path=wrist_prim_path,
                    resolution=(int(args.camera_size), int(args.camera_size)),
                )
                cam.set_focal_length(float(WRIST_CAMERA_PRESET["focal_length"]))
                cam.set_horizontal_aperture(float(WRIST_CAMERA_PRESET["horizontal_aperture"]))
                cam.set_vertical_aperture(float(WRIST_CAMERA_PRESET["vertical_aperture"]))
                cam.set_clipping_range(
                    float(WRIST_CAMERA_PRESET["clipping_range"][0]),
                    float(WRIST_CAMERA_PRESET["clipping_range"][1]),
                )
                cam.set_local_pose(
                    translation=np.asarray(WRIST_CAMERA_PRESET["local_position"], dtype=np.float64),
                    orientation=np.asarray(WRIST_CAMERA_PRESET["local_orientation_wxyz"], dtype=np.float64),
                    camera_axes="usd",
                )
            else:
                preset = CAMERA_PRESETS[cam_name]
                cam = Camera(
                    prim_path=preset["prim_path"],
                    resolution=(int(args.camera_size), int(args.camera_size)),
                )
                cam.set_focal_length(float(preset["focal_length"]))
                cam.set_horizontal_aperture(float(preset["horizontal_aperture"]))
                cam.set_vertical_aperture(float(preset["vertical_aperture"]))
                cam.set_clipping_range(
                    float(preset["clipping_range"][0]),
                    float(preset["clipping_range"][1]),
                )
                cam.set_world_pose(
                    position=np.asarray(preset["position"], dtype=np.float64),
                    orientation=np.asarray(preset["orientation_wxyz"], dtype=np.float64),
                    camera_axes="usd",
                )
            cameras[cam_name] = cam

        world.reset()
        robot.initialize()
        _art = _require_articulation(robot)
        _art.set_solver_position_iteration_count(32)
        _art.set_solver_velocity_iteration_count(16)
        _art.set_stabilization_threshold(0.005)
        apply_embodiment_runtime_control(
            robot,
            runtime_control,
            controller_profiles_path=CONTROLLER_PROFILES_PATH,
        )
        for cam in cameras.values():
            cam.initialize()

        arm_joint_names = list(embodiment.joint_names["arm"])
        frame_resolver = FrankaRobotiqFrameResolver.from_registry(registry, embodiment_id=str(args.embodiment_id))
        robot_snapshotter = RobotStateSnapshotter(robot, frame_resolver=frame_resolver)
        ik_controller = NullSpaceIKController(
            arm_joint_names=arm_joint_names,
            jacobian_link_name="base_link",
            damping=float(args.ik_damping),
            null_space_gain=0.0 if bool(args.no_nullspace) else 1.0,
            local_frame=(str(args.action_frame) == "local"),
        )
        thresholds = RelationThresholds()
        out_root = args.output_dir.expanduser().resolve() / task_spec.task_id
        out_root.mkdir(parents=True, exist_ok=True)

        variation_results: dict[str, list[dict[str, Any]]] = {}

        for vid in variation_ids:
            variation_results[vid] = []
            for ep_idx in range(int(args.num_episodes)):
                seed = int(args.episode_seed) + ep_idx
                episode = resolve_episode(
                    task_spec,
                    vid,
                    asset_registry_root=asset_registry_root,
                    episode_seed=seed,
                    background=background,
                    prim_root="/World/Objects",
                )
                _clear_prim_subtree(stage, "/World/Objects")
                load_resolved_episode_into_stage(
                    stage,
                    episode,
                    config=EpisodeRuntimeLoadConfig(
                        load_background=False,
                        load_objects=True,
                        restore_object_poses=True,
                    ),
                )
                world.reset()
                robot.initialize()
                _art = _require_articulation(robot)
                _art.set_solver_position_iteration_count(32)
                _art.set_solver_velocity_iteration_count(16)
                _art.set_stabilization_threshold(0.005)
                apply_embodiment_runtime_control(
                    robot,
                    runtime_control,
                    controller_profiles_path=CONTROLLER_PROFILES_PATH,
                )
                _apply_ready_pose(robot)
                _art_dofs = list(_art.dof_names)
                robot.set_joint_velocities({name: 0.0 for name in _art_dofs})
                restore_episode_object_poses(stage, episode)

                for _ in range(max(int(args.warmup_frames), 1)):
                    world.step(render=bool(cameras))

                evaluator = build_episode_condition_evaluator(
                    episode,
                    task_dir=task_dir,
                    config=TaskEvaluatorConfig(
                        goal_consecutive_steps=max(int(args.goal_consecutive_steps), 1),
                        fail_consecutive_steps=max(int(args.fail_consecutive_steps), 1),
                    ),
                )
                policy.reset(
                    instruction=episode.instruction,
                    metadata={"task_id": task_spec.task_id, "variation_id": vid, "episode_seed": seed},
                )

                logger = None
                if args.save_rollouts:
                    rollout_path = out_root / "rollouts" / vid / f"episode_{ep_idx:03d}_seed{seed}.pkl"
                    rollout_path.parent.mkdir(parents=True, exist_ok=True)
                    logger = PickleEpisodeStateLogger(
                        rollout_path,
                        EpisodeStateSnapshotter(
                            stage=stage,
                            episode=episode,
                            robot_snapshotter=RobotStateSnapshotter(robot, frame_resolver=frame_resolver),
                        ),
                        metadata={"task_id": task_spec.task_id, "variation_id": vid, "episode_seed": seed},
                    )

                success = False
                failed = False
                reason = "timeout"
                steps_run = 0

                try:
                    for step_idx in range(int(args.max_steps)):
                        images: dict[str, np.ndarray] = {}
                        for cam_name, cam in cameras.items():
                            rgba = cam.get_rgba()
                            if rgba is not None:
                                images[cam_name] = np.asarray(rgba[:, :, :3], dtype=np.uint8)

                        joint_pos_map = robot.get_joint_positions()
                        joint_vel_map = robot.get_joint_velocities()
                        arm_q = np.asarray([joint_pos_map[name] for name in arm_joint_names], dtype=np.float32)
                        arm_qd = np.asarray([joint_vel_map[name] for name in arm_joint_names], dtype=np.float32)
                        tool_pose = robot_snapshotter._tool_base_pose_world()
                        if tool_pose is not None:
                            eef_pos = np.asarray(tool_pose["position"], dtype=np.float64)
                            eef_quat_wxyz = align_base_link_quat_to_demo_frame(tool_pose["orientation_wxyz"])
                            eef_pose = np.concatenate([eef_pos, eef_quat_wxyz]).astype(np.float32)
                        else:
                            eef_pos = np.zeros(3, dtype=np.float64)
                            eef_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                            eef_pose = np.zeros(7, dtype=np.float32)
                        gripper_joints = robot.get_gripper_joint_positions()
                        # Match LoHoBench / merged_dataset_v5: sum of the 2 active gripper joints (q0 + q1).
                        gripper_vals = list(gripper_joints.values())[:2]
                        gripper_w = float(np.sum(gripper_vals)) if gripper_vals else 0.0

                        obs = EvalObservation(
                            step_index=step_idx,
                            task_id=task_spec.task_id,
                            variation_id=vid,
                            instruction=episode.instruction,
                            images=images,
                            joint_pos=arm_q,
                            joint_vel=arm_qd,
                            eef_pose=eef_pose,
                            gripper_width=gripper_w,
                        )
                        action = np.asarray(policy.act(obs), dtype=np.float32).reshape(-1)
                        if args.action_mode == "delta_eef":
                            if action.shape[0] < 7:
                                raise ValueError(f"delta_eef mode expects >=7D action, got shape {action.shape}")
                            arm_targets = ik_controller.compute_joint_targets(
                                robot,
                                current_pos=eef_pos,
                                current_quat_xyzw=wxyz_to_xyzw(eef_quat_wxyz),
                                se3_delta=action[:6],
                            )
                            # Demo/policy convention: gripper > 0.5 closes, <= 0.5 opens.
                            gripper_targets = _gripper_targets_from_legacy_action(
                                robot=robot,
                                gripper_action=float(action[6]),
                            )
                            arm_targets.update(gripper_targets)
                            robot.set_joint_position_targets(arm_targets)
                        else:
                            if action.shape[0] < 8:
                                raise ValueError(f"joint_pos mode expects >=8D action, got shape {action.shape}")
                            arm_targets = {name: float(val) for name, val in zip(arm_joint_names, action[:7])}
                            arm_targets.update(
                                _gripper_targets_from_legacy_action(
                                    robot=robot,
                                    gripper_action=float(action[7]),
                                )
                            )
                            robot.set_joint_position_targets(arm_targets)

                        for p_step in range(physics_steps_per_control):
                            world.step(render=bool(cameras) and p_step == physics_steps_per_control - 1)

                        step_eval = evaluate_episode_conditions(
                            stage,
                            episode,
                            evaluator=evaluator,
                            thresholds=thresholds,
                        )
                        steps_run = step_idx + 1
                        if logger is not None:
                            logger.log(
                                step_index=step_idx,
                                command={"raw_action": action.tolist(), "action_mode": str(args.action_mode)},
                                evaluation=step_eval,
                            )

                        if step_eval.terminated:
                            success = bool(step_eval.goal_passed)
                            failed = bool(step_eval.fail_passed)
                            reason = str(step_eval.reason or ("success" if success else "failed"))
                            break
                finally:
                    if logger is not None:
                        logger.close()

                ep_record = {
                    "episode_index": ep_idx,
                    "episode_seed": seed,
                    "instruction": episode.instruction,
                    "success": success,
                    "failed": failed,
                    "reason": reason,
                    "steps": steps_run,
                }
                variation_results[vid].append(ep_record)
                print(
                    f"[eval] {task_spec.task_id}/{vid} ep={ep_idx + 1}/{args.num_episodes} "
                    f"seed={seed} success={success} failed={failed} reason={reason} steps={steps_run}",
                    flush=True,
                )

        summary = _summarize(task_spec.task_id, variation_results)
        summary_path = out_root / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[eval] Saved summary to {summary_path}", flush=True)
        return summary
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        plan = _run_dry_run(args)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    _run_isaac_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
