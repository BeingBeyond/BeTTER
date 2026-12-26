"""Markovian Null-Space Differential IK controller for BeTTER policy evaluation.

Matches the paper's evaluation controller (v5 EEF-local target_pose delta +
single-step damped-least-squares IK with null-space posture regularization).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

FRANKA_JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ],
    dtype=np.float64,
)

# Paper default rest posture (elbow bent outward, neutral wrist)
DEFAULT_REST_POSE = np.array(
    [0.0, -0.785, 0.0, -1.57, 0.0, 1.57, 0.785],
    dtype=np.float64,
)

# The restored GenManip Franka + Robotiq USD aligns base_link directly with the
# recorded LeRobot eef_pose / merged_dataset_v5 gripper body frame (identity).
_R_BASE_LINK_TO_DEMO_FRAME = R.identity()


def wxyz_to_xyzw(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def xyzw_to_wxyz(quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def align_base_link_quat_to_demo_frame(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Normalize robot base_link quaternion (wxyz) into the demo eef_pose frame (wxyz)."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    return (q / norm) if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def apply_twist_to_pose(
    current_pos: Sequence[float] | np.ndarray,
    current_quat_xyzw: Sequence[float] | np.ndarray,
    twist: Sequence[float] | np.ndarray,
    *,
    local_rotation: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a 6D SE(3) delta [dx, dy, dz, drx, dry, drz] to a world pose.

    Args:
        current_pos: Current world position [x, y, z] in meters.
        current_quat_xyzw: Current world orientation quaternion [qx, qy, qz, qw].
        twist: 6D delta pose [dx, dy, dz, drx, dry, drz] (meters, axis-angle radians).
        local_rotation: When True (paper v5 default), both translation and rotation
            deltas are expressed in the current EEF local (body) frame. When False,
            deltas are applied in world frame.

    Returns:
        Tuple of (target_pos (3,), target_quat_xyzw (4,)).
    """
    pos = np.asarray(current_pos, dtype=np.float64).reshape(3)
    quat_xyzw = np.asarray(current_quat_xyzw, dtype=np.float64).reshape(4)
    delta = np.asarray(twist, dtype=np.float64).reshape(6)

    r_curr = R.from_quat(quat_xyzw)
    delta_pos = r_curr.apply(delta[:3]) if local_rotation else delta[:3]
    target_pos = pos + delta_pos

    delta_rot_vec = delta[3:6]
    if float(np.linalg.norm(delta_rot_vec)) < 1e-8:
        target_quat_xyzw = quat_xyzw.copy()
    else:
        r_delta = R.from_rotvec(delta_rot_vec)
        r_target = (r_curr * r_delta) if local_rotation else (r_delta * r_curr)
        target_quat_xyzw = r_target.as_quat()

    return target_pos, target_quat_xyzw


class NullSpaceIKController:
    """Single-step damped-least-squares IK with optional null-space posture regularization."""

    def __init__(
        self,
        *,
        arm_joint_names: Sequence[str],
        jacobian_link_name: str = "base_link",
        damping: float = 0.01,
        null_space_gain: float = 1.0,
        null_space_clip: float = 0.1,
        q_rest: Sequence[float] | np.ndarray = DEFAULT_REST_POSE,
        local_frame: bool = True,
    ) -> None:
        self.arm_joint_names = list(arm_joint_names)
        self.jacobian_link_name = str(jacobian_link_name)
        self.damping = float(damping)
        self.null_space_gain = float(null_space_gain)
        self.null_space_clip = float(null_space_clip)
        self.q_rest = np.asarray(q_rest, dtype=np.float64).reshape(len(self.arm_joint_names))
        self.local_frame = bool(local_frame)

    def _get_arm_jacobian(self, robot) -> np.ndarray:
        articulation = robot._require_articulation()
        view = articulation._articulation_view
        body_names = [
            str(name)
            for name in (getattr(view, "body_names", None) or getattr(view, "_body_names", None) or [])
        ]
        if self.jacobian_link_name not in body_names:
            raise RuntimeError(
                f"Jacobian link '{self.jacobian_link_name}' not found in {body_names}"
            )
        jacs = view.get_jacobians()
        if hasattr(jacs, "cpu"):
            jacs_np = jacs.cpu().numpy()
        else:
            jacs_np = np.asarray(view._backend_utils.to_numpy(jacs), dtype=np.float64)
        jacs_np = np.asarray(jacs_np, dtype=np.float64)

        body_idx = body_names.index(self.jacobian_link_name)
        # Fixed-base articulations omit root body 0 from get_jacobians()
        if jacs_np.shape[1] == len(body_names) - 1:
            jac_idx = max(body_idx - 1, 0)
        else:
            jac_idx = body_idx

        dof_names = robot._get_dof_names(articulation)
        joint_indices = [dof_names.index(name) for name in self.arm_joint_names]
        return jacs_np[0, jac_idx][:, joint_indices]

    def compute_joint_targets(
        self,
        robot,
        *,
        current_pos: Sequence[float] | np.ndarray,
        current_quat_xyzw: Sequence[float] | np.ndarray,
        se3_delta: Sequence[float] | np.ndarray,
    ) -> dict[str, float]:
        """Solve one Markovian IK step from the current measured state and 6D SE(3) delta."""
        joint_pos_map = robot.get_joint_positions()
        q = np.asarray([joint_pos_map[n] for n in self.arm_joint_names], dtype=np.float64)

        target_pos, target_quat_xyzw = apply_twist_to_pose(
            current_pos,
            current_quat_xyzw,
            se3_delta,
            local_rotation=self.local_frame,
        )

        pos_err = target_pos - np.asarray(current_pos, dtype=np.float64).reshape(3)
        r_curr = R.from_quat(np.asarray(current_quat_xyzw, dtype=np.float64).reshape(4))
        r_target = R.from_quat(target_quat_xyzw)
        rot_err = (r_target * r_curr.inv()).as_rotvec()
        error = np.concatenate([pos_err, rot_err])

        J = self._get_arm_jacobian(robot)
        lhs = J @ J.T + (self.damping ** 2) * np.eye(6, dtype=np.float64)
        J_pinv = J.T @ np.linalg.inv(lhs)

        dq_task = J_pinv @ error
        if self.null_space_gain > 0.0:
            proj = np.eye(len(self.arm_joint_names), dtype=np.float64) - J_pinv @ J
            dq_rest = np.clip(
                self.null_space_gain * (self.q_rest - q),
                -self.null_space_clip,
                self.null_space_clip,
            )
            dq_null = proj @ dq_rest
        else:
            dq_null = np.zeros_like(dq_task)

        q_target = q + dq_task + dq_null
        for i in range(min(len(q_target), len(FRANKA_JOINT_LIMITS))):
            q_target[i] = float(np.clip(q_target[i], FRANKA_JOINT_LIMITS[i, 0], FRANKA_JOINT_LIMITS[i, 1]))

        return {name: float(val) for name, val in zip(self.arm_joint_names, q_target)}
