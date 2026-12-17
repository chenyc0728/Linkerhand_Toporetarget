"""Read-only feedback boundaries. No SDK constructor or CAN transmit path."""

import time

import numpy as np

from .core import MIMIC, VelocityEstimate, finite, mul, rotate, unit

GROUPS = (0x01, 0x02, 0x03, 0x06)  # SDK get_current_status / process_response


def feedback_to_gui(codes):
    """Convert SDK get_state feedback order to the GUI's finger_move order."""
    if len(codes) != 20:
        raise ValueError("L20 needs twenty feedback slots")
    return list(codes[10:15]) + list(codes[5:10]) + list(codes[:5]) + list(codes[15:20])


class FeedbackGroups:
    """Decode received position groups from the audited SDK wire format.

    A complete snapshot needs four newly received, sufficiently close groups.
    Receive time is host monotonic, not a device acquisition timestamp.
    """

    def __init__(self, can_id, max_skew_ms=40):
        self.can_id = can_id
        self.max_skew_ns = int(max_skew_ms * 1e6)
        self.pending = {}
        self.seq = 0

    def receive(self, can_id, data, stamp_ns, *, is_rx=True):
        if not is_rx or can_id != self.can_id or len(data) != 6 or data[0] not in GROUPS:
            return None
        group = data[0]
        if group in self.pending or any(stamp_ns <= t for _, t in self.pending.values()):
            self.pending.clear()
        self.pending[group] = (list(data[1:]), stamp_ns)
        if len(self.pending) != 4:
            return None
        stamps = [self.pending[g][1] for g in GROUPS]
        codes = [x for g in GROUPS for x in self.pending[g][0]]
        self.pending.clear()
        if max(stamps) - min(stamps) > self.max_skew_ns:
            return None
        self.seq += 1
        return dict(
            seq=self.seq,
            stamp_ns=min(stamps),
            group_stamp_ns=stamps,
            group_skew_ms=(max(stamps) - min(stamps)) / 1e6,
            codes=codes,
            mapped=False,
            fault_status="unverified",
        )


class JointCalibration:
    """Explicit 16-axis piecewise measured code/radian curves; no assumed mapping."""

    def __init__(self, contract, calibration):
        self.contract = contract
        self.axes = calibration["axes"]
        if set(self.axes) != set(contract.active) or not calibration.get("calibration_id"):
            raise ValueError("calibration must identify all active axes")
        self.calibration_id = calibration["calibration_id"]
        slots = []
        for name in contract.active:
            a = self.axes[name]
            slots.append(a["slot"])
            codes, angles = np.asarray(a["codes"]), np.asarray(a["radians"])
            if (
                codes.ndim != 1
                or len(codes) < 2
                or codes.shape != angles.shape
                or not np.isfinite(angles).all()
                or not np.all(np.diff(codes) > 0)
                or codes[0] < 0
                or codes[-1] > 255
            ):
                raise ValueError(f"bad calibration for {name}")
        if set(slots) != {0, *range(5, 20)}:
            raise ValueError("expected 16 distinct non-reserved SDK slots")
        self.velocity = VelocityEstimate()

    def map(self, snapshot):
        q = np.zeros(21, np.float32)
        for name, i in zip(self.contract.active, self.contract.active_ids, strict=False):
            a = self.axes[name]
            code = snapshot["codes"][a["slot"]]
            if not a["codes"][0] <= code <= a["codes"][-1]:
                raise ValueError(f"out-of-calibration code for {name}")
            q[i] = np.interp(code, a["codes"], a["radians"])
        for passive, active, ratio in MIMIC:
            q[passive] = q[active] * ratio
        t = snapshot["stamp_ns"]
        first = self.velocity.previous is None
        qd = self.velocity.update(q, t)
        if first:
            return None  # wait for two distinct snapshots to estimate measured velocity
        return dict(
            snapshot,
            q=q.tolist(),
            qd=qd.tolist(),
            mapped=True,
            passive_estimated=True,
            calibration_id=self.calibration_id,
        )


def pen_in_base(message, contract, tag_in_base):
    """Camera observer emits source-Z pose in wrist-tag frame, wxyz internally."""
    if message.get("frame") != "wrist_tag" or message.get("basis") != "source_z":
        raise ValueError("pen frame or basis mismatch")
    pose = finite(message["pose"], (7,), "camera pose")
    tag = finite(tag_in_base, (7,), "T_base_tag")
    q = unit(tag[3:])
    return np.concatenate((tag[:3] + rotate(q, pose[:3]), mul(mul(q, unit(pose[3:])), contract.source_to_tracking)))


class FreshnessGate:
    def __init__(self, max_age_ms, kind):
        self.age_ns = int(max_age_ms * 1e6)
        self.kind = kind
        self.last_seq = -1
        self.last_stamp = -1

    def accept(self, msg, now_ns=None, *, new=True):
        if msg is None:
            raise ValueError(f"{self.kind}: disconnected")
        now_ns = time.perf_counter_ns() if now_ns is None else now_ns
        seq, stamp = msg["seq"], msg["stamp_ns"]
        if not isinstance(seq, int) or not isinstance(stamp, int):
            raise ValueError(f"{self.kind}: invalid sequence or timestamp")
        if not 0 <= now_ns - stamp <= self.age_ns:
            raise ValueError(f"{self.kind}: stale/future sample")
        if new and (seq <= self.last_seq or stamp <= self.last_stamp):
            raise ValueError(f"{self.kind}: duplicate or reordered sample")
        if not new and (seq != self.last_seq or stamp != self.last_stamp):
            raise ValueError(f"{self.kind}: inconsistent cache")
        if not msg.get("valid", False):
            raise ValueError(f"{self.kind}: invalid sample")
        self.last_seq, self.last_stamp = seq, stamp
        return (now_ns - stamp) / 1e6
