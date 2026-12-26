"""Lightweight, decoupled policy interfaces for BeTTER closed-loop evaluation."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import importlib
import io
import json
from typing import Any, Mapping
import urllib.request

import numpy as np


@dataclass(frozen=True)
class EvalObservation:
    """Single-step observation passed from the BeTTER evaluator to a policy."""

    step_index: int
    task_id: str
    variation_id: str
    instruction: str
    images: dict[str, np.ndarray] = field(default_factory=dict)
    joint_pos: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    joint_vel: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    eef_pose: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    gripper_width: float = 0.0


class BasePolicy:
    """Minimal policy interface for evaluating any VLA or control policy in BeTTER.

    Action convention:
    - ``delta_eef`` mode (default): 7-element float array
      ``[dx, dy, dz, drx, dry, drz, gripper]`` where ``gripper > 0.5`` closes
      and ``gripper <= 0.5`` opens (matching the released demonstrations and
      paper VLA checkpoints).
    - ``joint_pos`` mode: 8-element float array ``[q0..q6, gripper]`` containing
      target Franka arm joint positions (radians) and gripper command.
    """

    def reset(self, *, instruction: str, metadata: Mapping[str, Any] | None = None) -> None:
        del instruction, metadata

    def act(self, obs: EvalObservation) -> np.ndarray:
        raise NotImplementedError


class ZeroPolicy(BasePolicy):
    """No-op reference baseline used for smoke testing the evaluation loop."""

    def __init__(self, action_dim: int = 7) -> None:
        self._action_dim = int(action_dim)

    def act(self, obs: EvalObservation) -> np.ndarray:
        del obs
        return np.zeros(self._action_dim, dtype=np.float32)


class HttpPolicyClient(BasePolicy):
    """HTTP JSON policy client for decoupled VLA inference servers.

    Sends POST requests to ``{base_url}/reset`` (best-effort) and
    ``{base_url}/act`` (or directly to ``base_url`` when it already ends with
    ``/act``). Images are PNG-encoded as base64 strings when ``Pillow`` or
    ``imageio`` is available; otherwise raw shape metadata is omitted.
    """

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        cleaned = str(base_url).rstrip("/")
        if cleaned.endswith("/act"):
            self._act_url = cleaned
            self._reset_url = cleaned[:-4] + "/reset"
        else:
            self._act_url = cleaned + "/act"
            self._reset_url = cleaned + "/reset"
        self._timeout = float(timeout)

    def reset(self, *, instruction: str, metadata: Mapping[str, Any] | None = None) -> None:
        payload = {
            "instruction": str(instruction),
            "metadata": dict(metadata or {}),
        }
        try:
            self._post_json(self._reset_url, payload)
        except Exception:
            # Many lightweight VLA servers only implement /act and are stateless across resets.
            pass

    def act(self, obs: EvalObservation) -> np.ndarray:
        payload = {
            "step_index": int(obs.step_index),
            "task_id": str(obs.task_id),
            "variation_id": str(obs.variation_id),
            "instruction": str(obs.instruction),
            "joint_pos": [float(x) for x in obs.joint_pos.tolist()],
            "joint_vel": [float(x) for x in obs.joint_vel.tolist()],
            "eef_pose": [float(x) for x in obs.eef_pose.tolist()],
            "gripper_width": float(obs.gripper_width),
            "images": {
                cam: _encode_rgb_png_b64(img)
                for cam, img in sorted(obs.images.items())
            },
        }
        response = self._post_json(self._act_url, payload)
        action = response.get("action")
        if action is None:
            raise ValueError(f"Policy server response missing 'action' field: {response}")
        arr = np.asarray(action, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[0]
        return arr.reshape(-1)

    def _post_json(self, url: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw) if raw.strip() else {}
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from policy server, got {type(parsed)}")
        return parsed


def load_policy_from_spec(spec: str) -> BasePolicy:
    """Load a policy class or factory from ``module.path:AttrName``."""

    if ":" not in spec:
        raise ValueError(f"Expected --policy-spec in 'module.path:ClassName' format, got: {spec!r}")
    module_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, attr_name)
    policy = factory()
    if not hasattr(policy, "act"):
        raise TypeError(f"Loaded policy from {spec!r} does not define an .act(obs) method")
    return policy


def _encode_rgb_png_b64(image: np.ndarray) -> str:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    try:
        from PIL import Image  # type: ignore[import]

        Image.fromarray(arr).save(buf, format="PNG")
    except Exception:
        import imageio.v2 as imageio  # type: ignore[import]

        imageio.imwrite(buf, arr, format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")
