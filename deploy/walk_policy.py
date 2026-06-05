"""Walk policy: ONNX/OpenVINO locomotion controller with gait-phase clock."""

import time

import numpy as np
import onnxruntime as rt

from deploy.constants import DEFAULT_QPOS


def _quat2gvec(quat_wxyz: np.ndarray) -> np.ndarray:
    """Gravity vector in body frame from quaternion (w,x,y,z)."""
    w, x, y, z = quat_wxyz
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    gx = -2 * (x * z - y * w)
    gy = -2 * (y * z + x * w)
    gz = -1 + 2 * (x * x + y * y)
    return np.array([gx, gy, gz], dtype=np.float32)


def _is_openvino_device(device: str) -> bool:
    return device.lower().startswith("openvino")


def _parse_openvino_device(device: str) -> str:
    parts = device.split(":", 1)
    if len(parts) == 2:
        return parts[1].upper()
    return "CPU"


class _ORTBackend:
    """ONNX Runtime backend wrapper."""

    def __init__(self, onnx_path: str, device: str):
        available = rt.get_available_providers()
        providers = []
        if "cuda" in device.lower() and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self._session = rt.InferenceSession(onnx_path, providers=providers)
        self._tag = f"[ORT-{providers[0]}]"
        print(f"{self._tag} Walk policy loaded: {onnx_path}")

    def infer(self, obs: np.ndarray) -> np.ndarray:
        return self._session.run(["continuous_actions"], {"obs": obs})[0]

    @property
    def tag(self) -> str:
        return self._tag


class _OpenVINOBackend:
    """OpenVINO backend wrapper."""

    def __init__(self, onnx_path: str, ov_device: str = "CPU", npu_turbo: bool = True):
        import os

        import openvino as ov

        core = ov.Core()
        model = core.read_model(onnx_path)

        # Static batch=1 for NPU compatibility
        input_shape = model.input(0).partial_shape
        if input_shape.is_dynamic:
            static_shape = [1] + [d.get_length() for d in input_shape[1:]]
            model.reshape({model.input(0): static_shape})

        ov_config = {"PERFORMANCE_HINT": "LATENCY"}
        if ov_device == "CPU":
            ov_config["INFERENCE_NUM_THREADS"] = "1"
        elif ov_device == "NPU":
            # HGPT_NPU_TURBO=0 disables turbo (workaround for L0 fence errors)
            if npu_turbo and os.environ.get("HGPT_NPU_TURBO", "1") != "0":
                ov_config["NPU_TURBO"] = "YES"

        self._compiled_model = core.compile_model(model, ov_device, ov_config)
        self._inp_name = "obs"
        self._tag = f"[OpenVINO-{ov_device}]"

        turbo_state = ov_config.get("NPU_TURBO", "OFF")
        print(
            f"{self._tag} Walk policy loaded: {onnx_path}  "
            f"input={model.input(0).shape}  "
            f"output={model.output(0).shape}  "
            f"NPU_TURBO={turbo_state}"
        )

        self._infer_request = self._compiled_model.create_infer_request()

        # Warmup
        dummy = np.zeros([1, model.input(0).shape[1]], dtype=np.float32)
        for _ in range(20):
            self._infer_request.infer({self._inp_name: dummy})
        print(f"{self._tag} Warmup (20 iters) done.")

    def infer(self, obs: np.ndarray) -> np.ndarray:
        self._infer_request.infer({self._inp_name: obs})
        return self._infer_request.get_output_tensor(0).data.copy()

    @property
    def tag(self) -> str:
        return self._tag


class WalkPolicy:
    """Walk policy with 12-DoF lower-body action and gait phase clock.

    Supports ONNX Runtime (CPU/CUDA) and OpenVINO (CPU/NPU) backends via
    the ``device`` argument:

      - "cpu" / "cuda:0": ONNX Runtime
      - "openvino:CPU" / "openvino:NPU": OpenVINO
    """

    def __init__(
        self,
        onnx_path: str,
        action_dim: int = 12,
        action_scale: float = 0.5,
        infer_dt: float = 0.02,
        gait_freq: float = 1.2,
        device: str = "cpu",
    ):
        self.infer_dt = infer_dt
        self.action_dim = action_dim
        self.action_scale = action_scale

        # fmt: off
        self._actuator_ids = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        self._obs_joint_ids = np.array([
            0, 1, 2, 3, 4, 5,
            6, 7, 8, 9, 10, 11,
            12, 13, 14,
            15, 16, 17, 18,
            22, 23, 24, 25,
        ])
        # fmt: on
        self._default_qpos = DEFAULT_QPOS.copy()

        self.phase_dt = 2 * np.pi * infer_dt * gait_freq
        self._init_phase = np.array([0, np.pi])
        self._stance_phase = np.array([0.0, 0.0])

        self._step_ctr = 0
        self._timestamp_move2stop = 0
        self._phase = np.array([0, np.pi])
        self._foot_height = 0.05
        self._loco_task_mask = 0
        self._last_has_vel = 0
        self._last_action = np.zeros(action_dim, dtype=np.float32)

        # Select backend
        if _is_openvino_device(device):
            self._backend = _OpenVINOBackend(onnx_path, _parse_openvino_device(device))
        else:
            self._backend = _ORTBackend(onnx_path, device)

        # Latency tracking
        self._latencies: list[float] = []
        self._last_report_time: float = time.perf_counter()
        self._report_interval: float = 10.0  # seconds

    @property
    def default_qpos(self):
        return self._default_qpos.copy()

    def infer(self, root_quat, root_gyro, joint_qpos, joint_qvel, cmd_vel):
        """Run one walk-policy step.

        Args:
            root_quat: (4,) w,x,y,z
            root_gyro: (3,)
            joint_qpos: (29,)
            joint_qvel: (29,)
            cmd_vel: (3,)  [lin_x, lin_y, ang_yaw]

        Returns:
            motor_targets: (29,) full joint targets
        """
        nn_obs = self._get_obs(root_quat, root_gyro, joint_qpos, joint_qvel, cmd_vel)

        t0 = time.perf_counter()
        nn_action = self._backend.infer(nn_obs)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        self._latencies.append(dt)
        now = time.perf_counter()
        if now - self._last_report_time >= self._report_interval:
            self._last_report_time = now
            self.print_latency_stats()

        motor_targets = self._default_qpos.copy()
        motor_targets[self._actuator_ids] = (
            self._default_qpos[self._actuator_ids] + nn_action * self.action_scale
        )

        self._last_action = nn_action[0].copy()
        self._update_phase(cmd_vel)
        self._step_ctr += 1
        return motor_targets

    def get_latency_stats(self) -> dict:
        """Return latency statistics in milliseconds."""
        if not self._latencies:
            return {}
        arr = np.array(self._latencies)
        return {
            "count": len(arr),
            "last_ms": arr[-1],
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "mean_ms": float(arr.mean()),
            "p99_ms": float(np.percentile(arr, 99)),
        }

    def print_latency_stats(self) -> None:
        """Print inference latency summary."""
        stats = self.get_latency_stats()
        if not stats:
            return
        print(
            f"{self._backend.tag} Walk inference latency ({stats['count']} calls): "
            f"mean={stats['mean_ms']:.3f} ms, "
            f"min={stats['min_ms']:.3f} ms, "
            f"max={stats['max_ms']:.3f} ms, "
            f"p99={stats['p99_ms']:.3f} ms, "
            f"last={stats['last_ms']:.3f} ms"
        )

    def _get_obs(self, root_quat, root_gyro, joint_qpos, joint_qvel, cmd_vel):
        gvec = _quat2gvec(root_quat)
        gait_phase = np.hstack([np.cos(self._phase), np.sin(self._phase)])
        qpos_obs = (joint_qpos - self._default_qpos)[self._obs_joint_ids]
        qvel_obs = joint_qvel[self._obs_joint_ids]
        obs_cmd = np.hstack([self._loco_task_mask, cmd_vel])

        obs = np.concatenate([
            root_gyro,
            gvec,
            qpos_obs,
            qvel_obs,
            self._last_action,
            obs_cmd,
            [self._foot_height],
            gait_phase,
        ])
        return obs.reshape(1, -1).astype(np.float32)

    def _update_phase(self, cmd_vel):
        has_vel = float(np.linalg.norm(cmd_vel) > 0.2)
        had_vel = self._last_has_vel

        move2stop = (had_vel == 1.0) & (has_vel == 0.0)
        stop2move = (had_vel == 0.0) & (has_vel == 1.0)

        self._timestamp_move2stop = np.where(
            move2stop, self._step_ctr + 50, self._timestamp_move2stop
        )
        after_delay = self._step_ctr > self._timestamp_move2stop
        moving = np.where((has_vel == 0.0) & after_delay, 0.0, 1.0)

        new_phase = (self._phase + self.phase_dt + np.pi) % (2 * np.pi) - np.pi
        phase = np.where(moving, new_phase, self._stance_phase)
        phase = np.where(stop2move, self._init_phase, phase)
        self._phase = phase

        self._loco_task_mask = moving
        self._last_has_vel = has_vel
