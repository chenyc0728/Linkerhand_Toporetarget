"""Concurrent loopback synthetic streams and watchdog fault injection.

These messages model an already calibrated, stationary rig. They are explicitly
labeled synthetic and never interact with the SDK or a camera device.
"""

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import zmq

from .__main__ import BUNDLE, DEFAULT_CLIP, DEFAULT_MODEL, run
from .core import Clip, Contract, mul
from .feedback import FeedbackGroups, FreshnessGate, JointCalibration


def publish(stop, clip, camera_port, hand_port, scenario, begun, ready):
    context = zmq.Context.instance()
    camera = context.socket(zmq.PUB)
    hand = context.socket(zmq.PUB)
    for socket, port in ((camera, camera_port), (hand, hand_port)):
        socket.setsockopt(zmq.SNDHWM, 1)
        socket.bind(f"tcp://127.0.0.1:{port}")
    pose = clip.pen[0].copy()
    pose[3:] = mul(pose[3:], clip.contract.source_to_tracking * np.array([1, -1, -1, -1], np.float32))
    slots = [0, *range(5, 20)]
    axes = {
        name: dict(slot=slot, codes=[0, 255], radians=[-2.0, 2.0])
        for name, slot in zip(clip.contract.active, slots, strict=False)
    }
    calibration = JointCalibration(clip.contract, dict(calibration_id="synthetic-only", axes=axes))
    groups = FeedbackGroups(0x28)
    codes = [128] * 20
    seq = 0
    begun.set()
    start = None
    try:
        while not stop.is_set():
            now = time.perf_counter_ns()
            if ready.is_set() and start is None:
                start = now
            inject = start is not None and (now - start) / 1e9 > 0.6
            cm = dict(
                seq=seq,
                stamp_ns=now,
                publish_ns=time.perf_counter_ns(),
                valid=True,
                frame="wrist_tag",
                basis="source_z",
                calibration_id="synthetic-only",
                synthetic=True,
                pose=pose.tolist(),
                tags=4,
                faces=2,
                reproj_px=0.3,
            )
            if inject and scenario == "camera-invalid":
                cm["valid"] = False
            elif inject and scenario == "camera-stale":
                cm["stamp_ns"] -= 100_000_000
            elif inject and scenario == "reorder":
                cm["seq"] = 0
            elif inject and scenario == "quality":
                cm["faces"] = 1
            if not (inject and scenario == "camera-stop"):
                camera.send_json(cm)
            snapshot = None
            for i, group in enumerate((1, 2, 3, 6)):
                snapshot = groups.receive(0x28, [group, *codes[5 * i : 5 * i + 5]], now + i * 1000)
            hm = calibration.map(snapshot)
            if hm is not None:
                hm.update(valid=True, synthetic=True, publish_ns=time.perf_counter_ns(), fault_status="ok")
                if inject and scenario == "hand-fault":
                    hm["fault_status"] = "injected_fault"
                if not (inject and scenario == "hand-stop"):
                    hand.send_json(hm)
            seq += 1
            stop.wait(0.008)
    finally:
        camera.close(linger=0)
        hand.close(linger=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=BUNDLE)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--camera-port", type=int, default=15565)
    ap.add_argument("--hand-port", type=int, default=15566)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument(
        "--scenario",
        choices=(
            "healthy",
            "camera-stop",
            "camera-invalid",
            "camera-stale",
            "reorder",
            "quality",
            "hand-stop",
            "hand-fault",
        ),
        default="healthy",
    )
    args = ap.parse_args()
    if args.steps < 1:
        ap.error("steps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    contract = Contract(args.bundle / "contract.json")
    clip = Clip(contract, args.bundle / "clips" / (DEFAULT_CLIP + ".npz"))
    tag = args.output / "synthetic_tag.json"
    default = args.output / "synthetic_default_q.json"
    tag.write_text(json.dumps(dict(calibration_id="synthetic-only", pose_wxyz=[0, 0, 0, 1, 0, 0, 0])), encoding="utf-8")
    default.write_text(json.dumps([0] * 21), encoding="utf-8")
    # In addition to real loopback, verify decoder rejects partial and duplicate
    # groups, and the sample gate rejects future or out-of-order frames.
    fb = FeedbackGroups(0x28)
    assert fb.receive(0x28, [1, 1, 2, 3, 4, 5], 1) is None
    assert fb.receive(0x28, [2, 1, 2, 3, 4, 5], 2) is None
    assert fb.receive(0x28, [1, 1, 2, 3, 4, 5], 3) is None
    assert fb.receive(0x28, [3, 1, 2, 3, 4, 5], 4) is None
    assert fb.receive(0x28, [6, 1, 2, 3, 4, 5], 5) is None
    fb = FeedbackGroups(0x28, max_skew_ms=40)
    for group, stamp in zip((1, 2, 3, 6), (1, 2, 3, 41_000_001), strict=False):
        assert fb.receive(0x28, [group, 1, 2, 3, 4, 5], stamp) is None
    assert fb.receive(0x27, [1, 1, 2, 3, 4, 5], 42_000_000) is None
    assert fb.receive(0x28, [1, 1], 42_000_000) is None
    gate = FreshnessGate(40, "test")
    gate.accept(dict(seq=1, stamp_ns=1, valid=True), 2)
    for invalid in (dict(seq=1, stamp_ns=1, valid=True), dict(seq=2, stamp_ns=3, valid=True)):
        try:
            gate.accept(invalid, 2)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid stream data accepted")
    stop, begun, ready = threading.Event(), threading.Event(), threading.Event()
    worker = threading.Thread(
        target=publish, args=(stop, clip, args.camera_port, args.hand_port, args.scenario, begun, ready), daemon=True
    )
    worker.start()
    if not begun.wait(5):
        raise RuntimeError("synthetic publisher startup failed")
    log = args.output / f"{args.scenario}.jsonl"
    try:
        run(
            argparse.Namespace(
                bundle=args.bundle,
                clip=DEFAULT_CLIP,
                model=DEFAULT_MODEL,
                hold_steps=10,
                steps=args.steps,
                realtime=True,
                inject_fault=None,
                camera_port=args.camera_port,
                hand_port=args.hand_port,
                hand_calibration_id="synthetic-only",
                tag_in_base=tag,
                default_q=default,
                log=log,
                synthetic_streams=True,
                ready_event=ready,
            )
        )
    finally:
        stop.set()
        worker.join(timeout=3)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    expected = "COMPLETE" if args.scenario == "healthy" else "FAULT_LATCHED"
    if rows[-1]["state"] != expected or not any(row["type"] == "tick" for row in rows):
        raise AssertionError(f"unexpected benchmark outcome: {rows[-2:]}")
    if expected == "FAULT_LATCHED":
        reason = rows[-2]["reason"]
        expected_reason = {
            "camera-stop": "camera: stale",
            "camera-invalid": "camera: invalid",
            "camera-stale": "camera: stale",
            "reorder": "camera: duplicate",
            "quality": "camera quality",
            "hand-stop": "hand: stale",
            "hand-fault": "hand mapping",
        }[args.scenario]
        if expected_reason not in reason:
            raise AssertionError(f"wrong fault: {reason}")
        print("Latched fault:", reason)


if __name__ == "__main__":
    main()
