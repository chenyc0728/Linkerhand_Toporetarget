"""L20 contract, reference geometry and CPU policy math (no hardware imports)."""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DT = 0.02
ACTIVE = (0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)
MIMIC = ((4, 3, 1.1619), (8, 7, 0.8917), (12, 11, 0.8917), (16, 15, 0.8917), (20, 19, 0.8917))
AXIS = np.array([[0.1, 0, 0], [-0.1, 0, 0]], dtype=np.float32)
CONFIG = dict(
    control_mode="reference_residual",
    action_scale=0.5,
    action_residual_clip=[-0.6, 0.6],
    action_ema_alpha=0.5,
    ctrl_dt=DT,
    history_len=0,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"invalid {name}: {value.shape}, expected {shape}")
    return value


def unit(q):
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or np.any(abs(norm - 1) > 1e-4):
        raise ValueError("invalid unit quaternion")
    return q / norm


def rotate(q, v):
    xyz = q[..., 1:]
    t = 2 * np.cross(xyz, v)
    return v + q[..., :1] * t + np.cross(xyz, t)


def mul(a, b):
    av, bv = a[..., 1:], b[..., 1:]
    return np.concatenate(
        (
            a[..., :1] * b[..., :1] - (av * bv).sum(-1, keepdims=True),
            a[..., :1] * bv + b[..., :1] * av + np.cross(av, bv),
        ),
        -1,
    )


def bounded_points(pose):
    points = pose[..., None, :3] + rotate(unit(pose[..., None, 3:]), AXIS)
    return (0.15 * np.tanh(points / 0.15)).reshape(*pose.shape[:-1], 6)


@dataclass
class Contract:
    path: Path

    def __post_init__(self):
        self.path = Path(self.path)
        c = read_json(self.path)
        self.joints = tuple(c["joint_names"])
        self.links = tuple(c["link_names"])
        self.active = tuple(c["active_joint_names"])
        self.active_ids = [self.joints.index(n) for n in self.active]
        expected = ("thumb_cmc_yaw", "thumb_cmc_roll", "thumb_cmc_pitch", "thumb_mcp", "thumb_dip")
        expected += tuple(
            f"{f}_{j}" for f in ("index", "middle", "ring", "pinky") for j in ("mcp_roll", "mcp_pitch", "pip", "dip")
        )
        expected_links = (
            "hand_base_link",
            "thumb_metacarpals_base2",
            "thumb_metacarpals_base1",
            "thumb_metacarpals",
            "thumb_proximal",
            "thumb_distal",
        )
        expected_links += tuple(
            f"{f}_{j}"
            for f in ("index", "middle", "ring", "pinky")
            for j in ("metacarpals", "proximal", "middle", "distal")
        )
        if self.joints != expected or self.links != expected_links or tuple(self.active_ids) != ACTIVE:
            raise ValueError("contract does not match L20 left policy ordering")
        self.source_to_tracking = unit(finite(c["source_to_mjlab_quat_wxyz"], (4,), "basis"))
        if not np.allclose(self.source_to_tracking, [2**-0.5, 0, -(2**-0.5), 0], atol=1e-6):
            raise ValueError("unexpected pen basis")


class Clip:
    def __init__(self, contract, path):
        self.path = Path(path)
        index_path = self.path.parent / "index.json"
        index = read_json(index_path)
        entries = [e for e in index["clips"] if e["file"] == self.path.name]
        if index["frame_dt"] != DT or len(entries) != 1 or entries[0]["sha256"] != sha256(self.path):
            raise ValueError(f"clip index/hash mismatch: {self.path}")
        with np.load(self.path, allow_pickle=False) as data:
            n = len(data["reference_qpos"])
            if n == 0:
                raise ValueError("empty clip")
            self.q = finite(data["reference_qpos"], (n, 21), "reference_qpos")
            wrist = finite(data["wrist_pose_w"], (n, 7), "wrist_pose_w")
            pen = finite(data["object_pose_w"], (n, 7), "object_pose_w")
            links = finite(data["link_pos_w"], (n, 22, 3), "link_pos_w")
        for passive, active, ratio in MIMIC:
            if np.max(np.abs(self.q[:, passive] - ratio * self.q[:, active])) >= 1e-4:
                raise ValueError("reference mimic mismatch")
        inv = unit(wrist[:, 3:]) * np.array([1, -1, -1, -1], np.float32)
        self.pen = np.concatenate((rotate(inv, pen[:, :3] - wrist[:, :3]), mul(inv, unit(pen[:, 3:]))), -1)
        self.links = rotate(inv[:, None, :], links - wrist[:, None, :3])
        self.motion = np.concatenate((self.q, bounded_points(self.pen), self.links.reshape(n, 66)), -1)
        self.contract = contract
        self.index_path = index_path

    def __len__(self):
        return len(self.q)

    def observation(self, k, q, qd, pen, previous_raw, default_q=None):
        default = np.zeros(21, np.float32) if default_q is None else finite(default_q, (21,), "default q")
        if not 0 <= k < len(self):
            raise ValueError("reference frame out of range")
        return finite(
            np.concatenate(
                (
                    self.motion[k],
                    finite(q, (21,), "q") - default,
                    0.25 * finite(qd, (21,), "qd"),
                    bounded_points(finite(pen, (7,), "pen")),
                    finite(previous_raw, (16,), "previous raw"),
                )
            ),
            (157,),
            "observation",
        )


class Policy:
    def __init__(self, path):
        import onnxruntime as ort

        self.path = Path(path)
        self.runtime_version = ort.__version__
        self.sidecar = self.path.with_suffix(".config.json")
        if read_json(self.sidecar) != CONFIG:
            raise ValueError("policy sidecar does not match L20 deployment contract")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=["CPUExecutionProvider"])
        (self.input,) = self.session.get_inputs()
        (output,) = self.session.get_outputs()
        if (
            self.input.shape != [1, 157]
            or output.shape != [1, 16]
            or self.input.type != "tensor(float)"
            or output.type != "tensor(float)"
        ):
            raise ValueError("expected float32 ONNX [1,157] -> [1,16]")
        for _ in range(50):
            self(np.zeros(157, np.float32))

    def __call__(self, obs):
        (result,) = self.session.run(None, {self.input.name: finite(obs, (157,), "obs")[None]})
        return finite(result, (1, 16), "policy output")[0]


class ActionMap:
    def __init__(self, contract):
        self.ids = contract.active_ids
        self.raw = np.zeros(16, np.float32)
        self.ema = np.zeros(16, np.float32)

    def apply(self, qref, raw):
        raw = finite(raw, (16,), "raw action")
        residual = np.clip(0.5 * raw, -0.6, 0.6)
        ema = 0.5 * residual + 0.5 * self.ema
        target = finite(qref, (21,), "reference q")[self.ids] + ema
        self.raw = raw.copy()
        self.ema = ema
        return residual, ema, target


class VelocityEstimate:
    """Timestamp-aware position difference, updated only on fresh samples."""

    def __init__(self):
        self.previous = None
        self.velocity = np.zeros(21, np.float32)

    def update(self, q, stamp_ns):
        q = finite(q, (21,), "position for velocity")
        if self.previous is not None:
            old_stamp, old_q = self.previous
            dt = (stamp_ns - old_stamp) / 1e9
            if dt <= 0:
                raise ValueError("position timestamp did not advance")
            self.velocity = (q - old_q) / dt
        self.previous = (stamp_ns, q.copy())
        return self.velocity.copy()


def latency_ms(start_ns):
    return (time.perf_counter_ns() - start_ns) / 1e6
