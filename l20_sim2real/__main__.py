"""Run audited clips through the L20 actor and a log-only target sink."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from .core import DT, ActionMap, Clip, Contract, Policy, VelocityEstimate, latency_ms, read_json, sha256
from .feedback import FreshnessGate, pen_in_base

ROOT = Path(__file__).resolve().parents[1]
# Canonical tracked copy of the L20 clip/policy bundle (output/ is ignored).
BUNDLE = ROOT / "l20_sim2real/bundle"
DEFAULT_CLIP = "05_multi_axis_two_rotations/clip_001"
DEFAULT_MODEL = "l20_policy_allgroups10k_iter4000"


def dump(file, record):
    file.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def stats(values):
    if not values:
        return {}
    names = ("p50", "p95", "p99", "max")
    return dict(zip(names, np.percentile(values, [50, 95, 99, 100]).tolist(), strict=False))


class FakeTargetSink:
    """A target exists solely as a JSONL entry, with no transport to a hand."""

    def __init__(self, file):
        self.file = file

    def submit(self, record):
        dump(self.file, dict(record, sink="fake", submitted_ns=time.perf_counter_ns()))


class LatestSubscriber:
    def __init__(self, port):
        import zmq

        self.zmq = zmq
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.connect(f"tcp://127.0.0.1:{port}")
        self.cached = None

    def latest(self):
        try:
            self.cached = self.socket.recv_json(flags=self.zmq.NOBLOCK)
            return self.cached, True
        except self.zmq.Again:
            return self.cached, False

    def close(self):
        self.socket.close(linger=0)


def audit(bundle):
    contract = Contract(bundle / "contract.json")
    recipe = read_json(bundle / "recipe_all_groups.json")
    if recipe.get("schema") != "wuji_pen_spin_recipe:1" or len(set(recipe["groups"])) != 5:
        raise ValueError("invalid five-group recipe")
    count = 0
    for group in recipe["groups"]:
        folder = bundle / "clips" / group
        index = read_json(folder / "index.json")
        listed = {e["file"] for e in index["clips"]}
        if (
            index.get("schema") != "wuji_pen_spin_clips:1"
            or index["group_id"] != group
            or index["clip_count"] != len(listed)
            or listed != {p.name for p in folder.glob("*.npz")}
        ):
            raise ValueError(f"catalog mismatch in {group}")
        group_recipe = read_json(bundle / f"recipe_{group}.json")
        if group_recipe.get("schema") != recipe["schema"] or sorted(group_recipe["clips"]) != sorted(
            f"{group}/{Path(p).stem}" for p in listed
        ):
            raise ValueError(f"group recipe does not match catalog: {group}")
        for filename in sorted(listed):
            Clip(contract, folder / filename)
            count += 1
    if count != 40:
        raise ValueError(f"expected 40 clips, got {count}")
    print(f"Verified {count} clips and their SHA-256 catalog entries")
    for name in ("contract.json", "recipe_all_groups.json"):
        print(name, sha256(bundle / name))
    required = {"l20_policy_allgroups10k_iter4000", "l20_policy_allgroups10k_iter9999", "l20_policy_iter9999"}
    if not required <= {p.stem for p in bundle.glob("*.onnx")}:
        raise ValueError("bundle missing required handoff models")
    for path in sorted(bundle.glob("*.onnx")):
        policy = Policy(path)
        samples = []
        for _ in range(1000):
            start = time.perf_counter_ns()
            policy(np.zeros(157, np.float32))
            samples.append(latency_ms(start))
        print(path.name, sha256(path), stats(samples))
        print(policy.sidecar.name, sha256(policy.sidecar))


def run(args):
    contract = Contract(args.bundle / "contract.json")
    clip = Clip(contract, args.bundle / "clips" / (args.clip + ".npz"))
    policy = Policy(args.bundle / (args.model + ".onnx"))
    action = ActionMap(contract)
    velocity = VelocityEstimate()
    default_q = np.zeros(21, np.float32)
    if args.default_q:
        from .core import finite

        default_q = finite(read_json(args.default_q), (21,), "training default q")
    count = args.hold_steps + len(clip) - 1
    if args.steps is not None:
        count = min(count, args.steps)
    if count < 1 or args.hold_steps < 1:
        raise ValueError("need at least one HOLD tick and one total tick")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    camera = hand = None
    inference, camera_age, hand_age, communication, hand_communication, lateness = [], [], [], [], [], []
    if args.camera_port is not None:
        if args.hand_port is None or args.tag_in_base is None or args.default_q is None or not args.hand_calibration_id:
            raise ValueError(
                "stream mode requires hand port, its calibration ID, T_base_tag file and training default q"
            )
        camera = LatestSubscriber(args.camera_port)
        hand = LatestSubscriber(args.hand_port)
        tag = read_json(args.tag_in_base)
        camera_gate, hand_gate = FreshnessGate(40, "camera"), FreshnessGate(40, "hand")
        time.sleep(0.25)
    elif args.hand_port is not None:
        raise ValueError("stream mode requires camera and hand together")
    try:
        with args.log.open("x", encoding="utf-8") as log:
            dump(
                log,
                dict(
                    type="manifest",
                    schema=1,
                    source="streams" if camera else "reference_surrogate",
                    model=str(policy.path.resolve()),
                    clip=str(clip.path.resolve()),
                    contract=str(contract.path.resolve()),
                    default_q=default_q.tolist(),
                    hashes={
                        str(p.resolve()): sha256(p)
                        for p in (policy.path, policy.sidecar, clip.path, clip.index_path, contract.path)
                    },
                    software=dict(
                        python=platform.python_version(),
                        numpy=np.__version__,
                        onnxruntime=policy.runtime_version,
                        mjlab_contract_commit="641c836",
                    ),
                    implementation_hashes={
                        p.name: sha256(p)
                        for p in (
                            Path(__file__),
                            Path(__file__).with_name("core.py"),
                            Path(__file__).with_name("feedback.py"),
                        )
                    },
                    joint_names=contract.joints,
                    active_joint_names=contract.active,
                    hold_steps=args.hold_steps,
                    dt=DT,
                    calibration_id=tag.get("calibration_id") if camera else None,
                    hand_calibration_id=args.hand_calibration_id if camera else None,
                ),
            )
            sink = FakeTargetSink(log)
            ready = getattr(args, "ready_event", None)
            if ready is not None:
                ready.set()
            deadline = time.perf_counter_ns()
            state = "COMPLETE"
            for tick in range(count):
                if args.realtime or camera:
                    time.sleep(max(0, (deadline - time.perf_counter_ns()) / 1e9))
                now = time.perf_counter_ns()
                lateness.append(max(0, (now - deadline) / 1e6) if args.realtime or camera else 0)
                k = max(0, tick - args.hold_steps + 1)
                try:
                    if args.inject_fault == tick:
                        raise ValueError("injected feedback interruption")
                    if (args.realtime or camera) and now - deadline > int(DT * 1e9):
                        raise ValueError("policy deadline missed by more than one tick")
                    if camera:
                        (cm, cam_new), (hm, hand_new) = camera.latest(), hand.latest()
                        received = time.perf_counter_ns()
                        camera_age.append(camera_gate.accept(cm, received, new=cam_new))
                        hand_age.append(hand_gate.accept(hm, received, new=hand_new))
                        communication.append((received - cm["publish_ns"]) / 1e6)
                        hand_communication.append((received - hm["publish_ns"]) / 1e6)
                        if (
                            not cm["stamp_ns"] <= cm["publish_ns"] <= received
                            or cm.get("calibration_id") != tag["calibration_id"]
                            or not 0 <= cm["reproj_px"] <= 4
                            or cm["faces"] < 2
                            or cm["tags"] < 2
                            or bool(cm.get("synthetic")) != args.synthetic_streams
                        ):
                            raise ValueError("camera quality/calibration gate")
                        group_stamps = hm["group_stamp_ns"]
                        if (
                            not hm.get("mapped")
                            or hm.get("fault_status") != "ok"
                            or hm.get("calibration_id") != args.hand_calibration_id
                            or bool(hm.get("synthetic")) != args.synthetic_streams
                            or len(group_stamps) != 4
                            or min(group_stamps) != hm["stamp_ns"]
                            or max(group_stamps) - min(group_stamps) > 40e6
                            or not max(group_stamps) <= hm["publish_ns"] <= received
                        ):
                            raise ValueError("hand mapping or fault status unavailable")
                        pen = pen_in_base(cm, contract, tag["pose_wxyz"])
                        q, qd = hm["q"], hm["qd"]
                    else:
                        cm = hm = None
                        q = clip.q[k]
                        qd = velocity.update(q, tick * int(DT * 1e9))
                        pen = clip.pen[k]
                    obs = clip.observation(k, q, qd, pen, action.raw, default_q)
                    started = time.perf_counter_ns()
                    raw = policy(obs)
                    elapsed = latency_ms(started)
                    inference.append(elapsed)
                    if (args.realtime or camera) and time.perf_counter_ns() - deadline >= int(DT * 1e9):
                        raise ValueError("inference exceeded tick deadline")
                    residual, ema, target = action.apply(clip.q[k], raw)
                    sink.submit(
                        dict(
                            type="tick",
                            tick=tick,
                            frame=k,
                            phase="HOLD" if tick < args.hold_steps else "RUN",
                            planned_ns=deadline,
                            sampled_ns=now,
                            inference_ms=elapsed,
                            observation=obs.tolist(),
                            q=np.asarray(q).tolist(),
                            qd=np.asarray(qd).tolist(),
                            pen=np.asarray(pen).tolist(),
                            reference_pen=clip.pen[k].tolist(),
                            center_error_m=float(np.linalg.norm(np.asarray(pen)[:3] - clip.pen[k, :3])),
                            raw=raw.tolist(),
                            residual=residual.tolist(),
                            ema=ema.tolist(),
                            target=target.tolist(),
                            camera=cm,
                            hand=hm,
                        )
                    )
                    deadline += int(DT * 1e9)
                except Exception as e:
                    state = "FAULT_LATCHED"
                    dump(log, dict(type="fault", tick=tick, frame=k, reason=str(e), stamp_ns=time.perf_counter_ns()))
                    break
            summary = dict(
                type="summary",
                state=state,
                targets=len(inference) if state == "COMPLETE" else tick,
                inference_ms=stats(inference),
                camera_age_ms=stats(camera_age),
                hand_age_ms=stats(hand_age),
                camera_publish_to_receive_ms=stats(communication),
                hand_publish_to_receive_ms=stats(hand_communication),
                deadline_lateness_ms=stats(lateness),
            )
            dump(log, summary)
            print(json.dumps(summary, indent=2))
            return summary
    finally:
        if camera:
            camera.close()
            hand.close()


def replay(path):
    with path.open(encoding="utf-8") as f:
        manifest = json.loads(next(f))
        if manifest.get("type") != "manifest" or manifest.get("schema") != 1:
            raise ValueError("invalid log manifest")
        for filename, digest in manifest["hashes"].items():
            if sha256(filename) != digest:
                raise ValueError(f"replay artifact changed: {filename}")
        contract = Contract(manifest["contract"])
        clip = Clip(contract, manifest["clip"])
        policy = Policy(manifest["model"])
        action = ActionMap(contract)
        checked = 0
        fault = None
        summary = None
        for line in f:
            row = json.loads(line)
            if summary is not None:
                raise ValueError("log records exist after summary")
            if row["type"] == "fault" and fault is None:
                fault = row
                continue
            if row["type"] == "summary":
                summary = row
                continue
            if row["type"] != "tick" or fault is not None or row["tick"] != checked:
                raise ValueError("unexpected tick sequence")
            k = row["frame"]
            if k != max(0, checked - manifest["hold_steps"] + 1) or row["phase"] != (
                "HOLD" if checked < manifest["hold_steps"] else "RUN"
            ):
                raise ValueError("replay phase mismatch")
            obs = clip.observation(k, row["q"], row["qd"], row["pen"], action.raw, manifest["default_q"])
            raw = policy(obs)
            residual, ema, target = action.apply(clip.q[k], raw)
            for key, value in (
                ("observation", obs),
                ("raw", raw),
                ("residual", residual),
                ("ema", ema),
                ("target", target),
            ):
                np.testing.assert_allclose(value, row[key], rtol=0, atol=1e-5 if key == "observation" else 1e-4)
            checked += 1
        if (
            summary is None
            or summary["targets"] != checked
            or summary["state"] != ("FAULT_LATCHED" if fault else "COMPLETE")
            or fault is not None
            and fault["tick"] != checked
        ):
            raise ValueError("incomplete or inconsistent replay log")
        print(f"Replayed {checked} fake targets with matching observations and actions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("audit")
    check.add_argument("--bundle", type=Path, default=BUNDLE)
    execute = sub.add_parser("run")
    execute.add_argument("--bundle", type=Path, default=BUNDLE)
    execute.add_argument("--clip", default=DEFAULT_CLIP)
    execute.add_argument("--model", default=DEFAULT_MODEL)
    execute.add_argument("--hold-steps", type=int, default=50)
    execute.add_argument("--steps", type=int)
    execute.add_argument("--realtime", action="store_true")
    execute.add_argument("--inject-fault", type=int)
    execute.add_argument("--camera-port", type=int)
    execute.add_argument("--hand-port", type=int)
    execute.add_argument("--hand-calibration-id")
    execute.add_argument("--synthetic-streams", action="store_true", help="permit labeled synthetic stream messages")
    execute.add_argument("--tag-in-base", type=Path)
    execute.add_argument("--default-q", type=Path)
    execute.add_argument("--log", type=Path, required=True)
    again = sub.add_parser("replay")
    again.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        audit(args.bundle)
    elif args.command == "run":
        if run(args)["state"] != "COMPLETE":
            raise SystemExit(2)
    else:
        replay(args.log)


if __name__ == "__main__":
    main()
