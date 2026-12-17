"""Controlled restoration to the verified L20 V11 left open baseline.

This is a supervised, read-only-verified, single-finger-sequential baseline
re-zero tool. It only sends 0x41..0x45 serial frames whose active fields equal
the saved verified open baseline, and it refuses to write unless device
identity, health, stationary state, reserved slots, baseline windows and the
per-slot movement envelope all pass. Any anomaly stops further writes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from .axis_map import (
    ACTIVE_SLOTS,
    AXIS_SPECS,
    FINGER_COMMANDS,
    active_temperatures,
    build_finger_target_payload,
    load_calibration,
    verify_calibration_slots,
)
from .sdk_query import CURRENT, FAULT, POSITION, TEMPERATURE, ReadOnlyQueryBus

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = ROOT / "l20_sim2real/l20_v11_left_verified_open_baseline.json"
DEFAULT_CALIBRATION = ROOT / "l20_sim2real/l20_v11_left_provisional_calibration.json"
RESTORE_ORDER = ("index", "middle", "ring", "pinky", "thumb")
FINGER_INDEX = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}


def _settled_codes(samples, tail=5):
    if not samples:
        raise RuntimeError("no feedback samples for settle estimate")
    last = [list(codes) for _, codes in samples[-max(3, tail) :]]
    return [int(round(statistics.median(row[i] for row in last))) for i in range(20)]


def main():
    import can
    from can.interfaces.pcan import PcanBus

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channel", required=True)
    ap.add_argument("--can-id", type=lambda s: int(s, 0), required=True)
    ap.add_argument("--bitrate", type=int, required=True)
    ap.add_argument("--supervised", action="store_true", required=True)
    ap.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--finger", choices=("all", "thumb", "index", "middle", "ring", "pinky"), default="all")
    ap.add_argument("--observe-seconds", type=float, default=2.5)
    ap.add_argument("--period-ms", type=float, default=20)
    ap.add_argument(
        "--resend-hz",
        type=float,
        default=0.0,
        help="re-send the same baseline frame at this rate while observing (0 disables)",
    )
    ap.add_argument("--max-temperature-c", type=float, default=65)
    ap.add_argument("--max-delta-counts", type=int, default=12)
    ap.add_argument("--max-overshoot-counts", type=int, default=3)
    ap.add_argument("--residual-tolerance-counts", type=int, default=2)
    ap.add_argument(
        "--dry-run", action="store_true", help="verify and record planned frames without any position write"
    )
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    if args.can_id != 0x28 or args.bitrate != 1000000:
        ap.error("this experiment is restricted to the verified left L20 interface")
    if not 0.5 <= args.observe_seconds <= 5:
        ap.error("observe-seconds must be 0.5..5")
    if not 10 <= args.period_ms <= 50:
        ap.error("period must be 10..50 ms")
    if args.resend_hz != 0 and not 5 <= args.resend_hz <= 50:
        ap.error("resend-hz must be 0 or 5..50 Hz")
    if args.max_temperature_c <= 0 or args.max_delta_counts < 0 or args.max_overshoot_counts < 0:
        ap.error("invalid safety limits")
    if args.residual_tolerance_counts < 0:
        ap.error("negative residual tolerance")

    calibration = load_calibration(args.calibration)
    verify_calibration_slots(calibration)
    target = json.loads(args.target.read_text(encoding="utf-8"))
    original_codes = target.get("original_feedback_codes20", target.get("codes20"))
    command_codes = target.get("command_codes20", original_codes)
    expected_codes = target.get("expected_feedback_codes20", original_codes)
    if original_codes is None:
        raise SystemExit("target baseline lacks feedback codes")
    for label, codes in (("original", original_codes), ("command", command_codes), ("expected", expected_codes)):
        if len(codes) != 20 or any(not isinstance(v, int) or not 0 <= v <= 255 for v in codes):
            raise SystemExit(f"{label} baseline must contain twenty integer codes 0..255")
        if any(codes[slot] != 0 for slot in (1, 2, 3, 4)):
            raise SystemExit(f"{label} baseline reserved slots must be zero")
    for axis, spec in AXIS_SPECS.items():
        expected = expected_codes[spec["slot"]]
        low, high = spec["baseline_window"]
        if not low <= expected <= high:
            raise SystemExit(f"expected feedback {axis}={expected} outside verified window [{low}, {high}]")
        command = command_codes[spec["slot"]]
        tlow, thigh = spec["target_bounds"]
        if not tlow <= command <= thigh:
            raise SystemExit(f"command target {axis}={command} outside safe target bounds [{tlow}, {thigh}]")
        if "active_axis_codes" in target and target["active_axis_codes"].get(axis) != original_codes[spec["slot"]]:
            raise SystemExit(f"target active_axis_codes mismatch for {axis}")
        if "command_axis_codes" in target and target["command_axis_codes"].get(axis) != command:
            raise SystemExit(f"target command_axis_codes mismatch for {axis}")
        if "expected_feedback_axis_codes" in target and target["expected_feedback_axis_codes"].get(axis) != expected:
            raise SystemExit(f"target expected_feedback_axis_codes mismatch for {axis}")
    for finger_index, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        payload = build_finger_target_payload(finger_index, command_codes)
        declared = target.get("serial_frames_by_finger", {}).get(finger)
        if declared is not None and list(payload[1:]) != list(declared):
            raise SystemExit(f"target serial frame mismatch for {finger}")

    log_rows = []
    phase = "preflight"
    state = "FAULT_LATCHED"
    target_count = 0
    resend_count = 0
    samples_all = []
    initial = None
    finger_results = []
    planned_frames = []
    target_ready = False

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("x", encoding="utf-8") as out:

        def record(kind, **values):
            row = dict(type=kind, **values)
            log_rows.append(row)
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()

        record(
            "manifest",
            device="L20 V11 left",
            channel=args.channel,
            can_id=args.can_id,
            bitrate=args.bitrate,
            protocol="L20 V10/V11 V1.0.6",
            clock="host_perf_counter_ns",
            mode="single_finger_serial_baseline_restore",
            supervised=True,
            dry_run=bool(args.dry_run),
            target_baseline_id=target.get("baseline_id"),
            target_source_log=target.get("source_log"),
            finger_scope=args.finger,
            observe_seconds=args.observe_seconds,
            period_ms=args.period_ms,
            resend_hz=args.resend_hz,
            max_temperature_c=args.max_temperature_c,
            max_delta_counts=args.max_delta_counts,
            max_overshoot_counts=args.max_overshoot_counts,
            residual_tolerance_counts=args.residual_tolerance_counts,
            calibration_id=calibration.get("calibration_id"),
            calibration_status=calibration.get("status"),
        )

        try:
            with PcanBus(
                channel=args.channel,
                bitrate=args.bitrate,
                state=can.BusState.ACTIVE,
                receive_own_messages=False,
            ) as bus:
                reader = ReadOnlyQueryBus(bus, args.can_id, can)

                def query(code):
                    response = reader.query(code)
                    record("read", phase=phase, **response)
                    return response["data"][1:]

                def health(*, full=False):
                    faults = [query(code) for code in FAULT]
                    if any(faults[0][:1] + faults[1] + faults[2] + faults[3]):
                        raise RuntimeError("active joint reported a fault")
                    temperatures = [query(code) for code in TEMPERATURE]
                    active_temps = active_temperatures(temperatures)
                    if max(active_temps.values()) > args.max_temperature_c:
                        raise RuntimeError(f"active joint temperature exceeds {args.max_temperature_c} C")
                    current = [query(code) for code in CURRENT] if full else None
                    values = {}
                    for code, data in zip(FAULT, faults, strict=False):
                        values[f"0x{code:02X}"] = data
                    for code, data in zip(TEMPERATURE, temperatures, strict=False):
                        values[f"0x{code:02X}"] = data
                    if current is not None:
                        for code, data in zip(CURRENT, current, strict=False):
                            values[f"0x{code:02X}"] = data
                    record(
                        "health",
                        phase=phase,
                        full=full,
                        stamp_ns=time.perf_counter_ns(),
                        values=values,
                        active_temperatures_c=active_temps,
                        max_active_temperature_c=max(active_temps.values()),
                    )
                    return active_temps

                def positions():
                    query_start = time.perf_counter_ns()
                    group_values = {}
                    group_times = {}
                    for group in POSITION:
                        response = reader.query(group)
                        record("read", phase=phase, **response)
                        group_index = POSITION.index(group)
                        group_times[group_index] = response["receive_ns"]
                        group_values[group_index] = response["data"][1:]
                    query_end = time.perf_counter_ns()
                    codes = [value for gi in range(4) for value in group_values[gi]]
                    group_receive = [group_times[gi] for gi in range(4)]
                    samples_all.append((phase, query_start, codes))
                    record(
                        "positions",
                        phase=phase,
                        stamp_ns=query_start,
                        query_end_ns=query_end,
                        group_receive_ns=group_receive,
                        codes=codes,
                    )
                    if any(codes[slot] != 0 for slot in (1, 2, 3, 4)):
                        raise RuntimeError("reserved feedback slots are no longer zero")
                    if target_ready:
                        for slot in ACTIVE_SLOTS:
                            low = min(initial[slot], command_codes[slot]) - args.max_overshoot_counts
                            high = max(initial[slot], command_codes[slot]) + args.max_overshoot_counts
                            if not low <= codes[slot] <= high:
                                raise RuntimeError(
                                    f"active slot {slot} feedback exceeded the baseline-restore envelope"
                                )
                    return codes

                if query(0xC3) != [0x28] or query(0xC4) != [11, 1, 0] or query(0xC2) != [1, 0, 10]:
                    raise RuntimeError("device identity/firmware differs from verified hand")
                health(full=True)
                initial = positions()
                for _ in range(4):
                    time.sleep(0.02)
                    if any(abs(a - b) > 1 for a, b in zip(initial, positions(), strict=False)):
                        raise RuntimeError("initial hand feedback is not stationary")

                order = list(RESTORE_ORDER) if args.finger == "all" else [args.finger]
                for finger in order:
                    finger_index = FINGER_INDEX[finger]
                    payload = build_finger_target_payload(finger_index, command_codes)
                    active_diffs = {}
                    for axis, spec in AXIS_SPECS.items():
                        if spec["finger_index"] != finger_index:
                            continue
                        current_code = initial[spec["slot"]]
                        command_code = command_codes[spec["slot"]]
                        expected_code = expected_codes[spec["slot"]]
                        active_diffs[axis] = dict(
                            slot=spec["slot"],
                            current=current_code,
                            command_target=command_code,
                            expected_feedback=expected_code,
                            original_feedback=original_codes[spec["slot"]],
                            delta=command_code - current_code,
                        )
                    max_delta = max((abs(v["delta"]) for v in active_diffs.values()), default=0)
                    if max_delta > args.max_delta_counts:
                        raise RuntimeError(
                            f"{finger} baseline restore delta {max_delta} exceeds {args.max_delta_counts} counts"
                        )
                    planned = dict(
                        finger=finger,
                        finger_index=finger_index,
                        finger_command=FINGER_COMMANDS[finger_index],
                        payload=list(payload),
                        active_diffs=active_diffs,
                        max_abs_delta_counts=max_delta,
                        needed=max_delta > 0,
                    )
                    planned_frames.append(planned)
                    record("plan", phase=phase, **planned)
                    target_ready = True

                if args.dry_run:
                    state = "DRY_RUN"
                    record("result", state=state, initial_codes=initial, planned_frames=planned_frames, motion_frames=0)
                else:
                    period_ns = int(args.period_ms * 1e6)

                    def observe(duration, observe_phase, planned, resend_hz):
                        deadline = time.perf_counter_ns()
                        end = deadline + int(duration * 1e9)
                        resend_ns = int(1e9 / resend_hz) if resend_hz > 0 else None
                        next_resend = time.perf_counter_ns() + resend_ns if resend_ns else None
                        phase_samples = []
                        while deadline < end:
                            time.sleep(max(0, (deadline - time.perf_counter_ns()) / 1e9))
                            if next_resend is not None and time.perf_counter_ns() >= next_resend:
                                send_frame(planned, resent=True)
                                now = time.perf_counter_ns()
                                next_resend = max(next_resend + resend_ns, now)
                            codes = positions()
                            phase_samples.append((time.perf_counter_ns(), codes))
                            deadline = max(deadline + period_ns, time.perf_counter_ns())
                        return phase_samples

                    def send_frame(planned, *, resent=False):
                        nonlocal target_count, resend_count
                        if bus.recv(timeout=0) is not None:
                            raise RuntimeError("unexpected queued CAN traffic before baseline frame")
                        payload = bytes(planned["payload"])
                        request = can.Message(arbitration_id=args.can_id, data=payload, is_extended_id=False)
                        sent = time.perf_counter_ns()
                        bus.send(request, timeout=0.05)
                        target_count += 1
                        if resent:
                            resend_count += 1
                        record(
                            "target",
                            phase=phase,
                            finger=planned["finger"],
                            sent_ns=sent,
                            data=list(payload),
                            active_diffs=planned["active_diffs"],
                            resent=resent,
                        )
                        response = bus.recv(timeout=0.05)
                        if (
                            response is None
                            or response.arbitration_id != args.can_id
                            or not response.is_rx
                            or response.is_error_frame
                            or response.is_remote_frame
                            or response.is_extended_id
                            or len(response.data) != 7
                            or response.data[0] != planned["finger_command"]
                        ):
                            raise RuntimeError("invalid baseline restore response")
                        record(
                            "ack",
                            phase=phase,
                            receive_ns=time.perf_counter_ns(),
                            data=list(response.data),
                            resent=resent,
                        )
                        return sent

                    for planned in planned_frames:
                        finger = planned["finger"]
                        if not planned["needed"]:
                            record(
                                "finger_result",
                                phase=phase,
                                finger=finger,
                                skipped=True,
                                reason="already at target baseline",
                            )
                            finger_results.append(dict(finger=finger, skipped=True))
                            continue
                        phase = f"restore_{finger}"
                        send_frame(planned)
                        phase_samples = observe(args.observe_seconds, phase, planned, args.resend_hz)
                        health(full=False)
                        steady = _settled_codes([(t, c) for t, c in phase_samples])
                        residuals = {
                            axis: steady[spec["slot"]] - expected_codes[spec["slot"]]
                            for axis, spec in AXIS_SPECS.items()
                            if spec["finger_index"] == FINGER_INDEX[finger]
                        }
                        finger_result = dict(
                            finger=finger,
                            skipped=False,
                            settled_codes=steady,
                            residuals=residuals,
                            max_abs_residual_counts=max(abs(v) for v in residuals.values()),
                        )
                        record("finger_result", phase=phase, **finger_result)
                        finger_results.append(finger_result)

                    health(full=True)
                    phase = "final"
                    final_codes = positions()
                    # Let the final snapshot settle briefly without writes.
                    final_samples = [(time.perf_counter_ns(), final_codes)]
                    for _ in range(4):
                        time.sleep(args.period_ms / 1000)
                        final_samples.append((time.perf_counter_ns(), positions()))
                    settled = _settled_codes(final_samples)
                    residuals = {
                        axis: dict(
                            slot=spec["slot"],
                            code=settled[spec["slot"]],
                            expected=expected_codes[spec["slot"]],
                            residual=settled[spec["slot"]] - expected_codes[spec["slot"]],
                            command_target=command_codes[spec["slot"]],
                            original_feedback=original_codes[spec["slot"]],
                            delta_from_original=settled[spec["slot"]] - original_codes[spec["slot"]],
                        )
                        for axis, spec in AXIS_SPECS.items()
                    }
                    max_residual = max(abs(v["residual"]) for v in residuals.values())
                    state = "COMPLETE" if max_residual <= args.residual_tolerance_counts else "BASELINE_RESIDUAL"
                    record(
                        "result",
                        state=state,
                        initial_codes=initial,
                        original_feedback_codes=original_codes,
                        command_codes=command_codes,
                        expected_feedback_codes=expected_codes,
                        settled_codes=settled,
                        residuals=residuals,
                        max_abs_residual_counts=max_residual,
                        finger_results=finger_results,
                        motion_frames=target_count,
                        resend_frames=resend_count,
                    )
        except Exception as error:
            record(
                "fault",
                phase=phase,
                reason=str(error),
                stamp_ns=time.perf_counter_ns(),
                motion_frames=target_count,
                note="no further position frames are written after a fault latch",
            )
            print(f"Baseline restore stopped: {error}")
        summary = dict(
            state=state,
            finger_scope=args.finger,
            dry_run=bool(args.dry_run),
            motion_frames=target_count,
            resend_frames=resend_count,
            position_samples=len(samples_all),
            planned_fingers=[p["finger"] for p in planned_frames if p["needed"]],
            max_planned_delta_counts=max((p["max_abs_delta_counts"] for p in planned_frames), default=0),
        )
        record("summary", **summary)
        print(json.dumps(summary, indent=2))
    if state not in ("COMPLETE", "ALREADY_AT_BASELINE", "DRY_RUN"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
