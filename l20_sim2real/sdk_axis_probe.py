"""Supervised L20 V11 single-axis bounded microstep for any active axis.

This is a bounded identification experiment, independent of the policy. It
queries device identity, faults, temperatures, current codes, all twenty
position slots and the selected finger's six-byte serial position frame before
any motion. It then writes ONE per-finger serial frame (0x41..0x45) that changes
only the selected active field by 1..12 counts, observes at 50 Hz, returns to
the measured baseline, and checks health again. Any anomalous feedback or fault
stops all further writes and latches the experiment.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .axis_map import (
    ACTIVE_AXES,
    ACTIVE_SLOTS,
    AXIS_SPECS,
    active_temperatures,
    build_serial_payload,
    crosscheck_serial,
    load_calibration,
    verify_calibration_slots,
)
from .axis_metrics import parse_probe_log
from .sdk_query import CURRENT, FAULT, POSITION, TEMPERATURE, ReadOnlyQueryBus

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = ROOT / "l20_sim2real/l20_v11_left_provisional_calibration.json"


def main():
    import can
    from can.interfaces.pcan import PcanBus

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channel", required=True)
    ap.add_argument("--can-id", type=lambda s: int(s, 0), required=True)
    ap.add_argument("--bitrate", type=int, required=True)
    ap.add_argument("--supervised", action="store_true", required=True)
    ap.add_argument("--axis", choices=ACTIVE_AXES, default="index_pip")
    ap.add_argument("--counts", type=int, default=5)
    ap.add_argument(
        "--sign", type=int, choices=(-1, 1), default=-1, help="-1 decreases the target code, +1 increases it"
    )
    ap.add_argument("--observe-seconds", type=float, default=0.8)
    ap.add_argument("--start-delay-seconds", type=float, default=0)
    ap.add_argument("--period-ms", type=float, default=20)
    ap.add_argument("--max-temperature-c", type=float, default=65)
    ap.add_argument("--max-coupling-counts", type=int, default=3)
    ap.add_argument("--target-overshoot-counts", type=int, default=3)
    ap.add_argument("--restore-tolerance-counts", type=int, default=2)
    ap.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
        help="provisional calibration JSON used to cross-check slot mapping",
    )
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    if args.can_id != 0x28 or args.bitrate != 1000000:
        ap.error("this experiment is restricted to the verified left L20 interface")
    if not 1 <= args.counts <= 12:
        ap.error("counts must be 1..12")
    if not 0.6 <= args.observe_seconds <= 2 or not 0 <= args.start_delay_seconds <= 5:
        ap.error("observe 0.6–2 s and start delay 0–5 s")
    if not 10 <= args.period_ms <= 50:
        ap.error("period must be 10–50 ms")
    if args.max_coupling_counts < 0 or args.target_overshoot_counts < 0:
        ap.error("negative safety envelope")
    if args.restore_tolerance_counts < 0:
        ap.error("negative restore tolerance")

    calibration = load_calibration(args.calibration)
    verify_calibration_slots(calibration)
    spec = AXIS_SPECS[args.axis]
    slot = spec["slot"]
    target_delta = args.sign * args.counts
    phase = "preflight"
    state = "FAULT_LATCHED"
    target_count = 0
    observations = []
    initial = None
    step_target_code = None
    log_rows = []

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
            test_axis=args.axis,
            axis=args.axis,
            relative_code=target_delta,
            counts=args.counts,
            sign=args.sign,
            supervised=True,
            mode="single_finger_serial",
            finger_command=spec["finger_command"],
            finger=spec["finger"],
            serial_index=spec["serial_index"],
            serial_field=spec["serial_field"],
            feedback_slot=slot,
            position_group=spec["position_group"],
            calibration_id=calibration.get("calibration_id"),
            calibration_status=calibration.get("status"),
            period_ms=args.period_ms,
            observe_seconds=args.observe_seconds,
            max_temperature_c=args.max_temperature_c,
            max_coupling_counts=args.max_coupling_counts,
            target_overshoot_counts=args.target_overshoot_counts,
            restore_tolerance_counts=args.restore_tolerance_counts,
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
                    query_order = (spec["position_group"],) + tuple(
                        group for group in POSITION if group != spec["position_group"]
                    )
                    for group in query_order:
                        response = reader.query(group)
                        record("read", phase=phase, **response)
                        group_index = POSITION.index(group)
                        group_times[group_index] = response["receive_ns"]
                        group_values[group_index] = response["data"][1:]
                    query_end = time.perf_counter_ns()
                    codes = [value for gi in range(4) for value in group_values[gi]]
                    group_receive = [group_times[gi] for gi in range(4)]
                    observations.append((phase, query_start, codes))
                    record(
                        "positions",
                        phase=phase,
                        stamp_ns=query_start,
                        query_end_ns=query_end,
                        group_receive_ns=group_receive,
                        codes=codes,
                    )
                    if initial is not None:
                        for other in ACTIVE_SLOTS:
                            if other == slot:
                                continue
                            if abs(codes[other] - initial[other]) > args.max_coupling_counts:
                                raise RuntimeError(f"unexpected feedback change on active slot {other}")
                        if step_target_code is not None:
                            low = min(initial[slot], step_target_code) - args.target_overshoot_counts
                            high = max(initial[slot], step_target_code) + args.target_overshoot_counts
                            if not low <= codes[slot] <= high:
                                raise RuntimeError("selected axis feedback exceeded the microstep envelope")
                    return codes

                if query(0xC3) != [0x28] or query(0xC4) != [11, 1, 0] or query(0xC2) != [1, 0, 10]:
                    raise RuntimeError("device identity/firmware differs from verified hand")
                health(full=True)
                initial = positions()
                for _ in range(4):
                    time.sleep(0.02)
                    if any(abs(a - b) > 1 for a, b in zip(initial, positions(), strict=False)):
                        raise RuntimeError("initial hand feedback is not stationary")

                serial = query(spec["finger_command"])
                if len(serial) != 6:
                    raise RuntimeError("unexpected serial position payload length")
                crosscheck = crosscheck_serial(args.axis, serial, initial)
                record("serial_crosscheck", phase=phase, **crosscheck)
                if not crosscheck["ok"]:
                    raise RuntimeError("serial position feedback disagrees with parallel position groups")

                baseline_code = int(initial[slot])
                window_low, window_high = spec["baseline_window"]
                if not window_low <= baseline_code <= window_high:
                    raise RuntimeError(
                        f"{args.axis} baseline {baseline_code} is outside the verified open-baseline window "
                        f"[{window_low}, {window_high}]"
                    )
                target_low, target_high = spec["target_bounds"]
                if not target_low <= baseline_code <= target_high:
                    raise RuntimeError("baseline is outside the safe target bounds")
                step_target = baseline_code + target_delta
                if not 0 <= step_target <= 255 or not target_low <= step_target <= target_high:
                    raise RuntimeError(
                        f"target {step_target} is outside the safe target bounds [{target_low}, {target_high}]"
                    )
                # Confirm the payload changes exactly one serial field.
                probe_payload = build_serial_payload(args.axis, serial, step_target)
                differences = [i for i, (a, b) in enumerate(zip(serial, probe_payload[1:], strict=False)) if a != b]
                if differences != [spec["serial_index"]]:
                    raise RuntimeError("serial payload does not change exactly one field")

                record(
                    "baseline",
                    axis=args.axis,
                    serial=serial,
                    serial_target_baseline=int(serial[spec["serial_index"]]),
                    baseline_code=baseline_code,
                    step_target=step_target,
                    target_code=step_target,
                    finger_command=spec["finger_command"],
                    serial_index=spec["serial_index"],
                    feedback_slot=slot,
                    baseline_window=list(spec["baseline_window"]),
                    target_bounds=list(spec["target_bounds"]),
                )
                step_target_code = step_target

                def command_frame(target, frame_phase):
                    nonlocal target_count
                    if target not in (baseline_code, step_target):
                        raise ValueError("target outside single-axis microstep")
                    if abs(target - baseline_code) > args.counts:
                        raise ValueError("target outside count limit")
                    if bus.recv(timeout=0) is not None:
                        raise RuntimeError("unexpected queued CAN traffic before microstep")
                    payload = build_serial_payload(args.axis, serial, target)
                    request = can.Message(arbitration_id=args.can_id, data=payload, is_extended_id=False)
                    sent = time.perf_counter_ns()
                    bus.send(request, timeout=0.05)
                    target_count += 1
                    record(
                        "target",
                        phase=frame_phase,
                        axis=args.axis,
                        sent_ns=sent,
                        data=list(payload),
                        target_code=target,
                        baseline_code=baseline_code,
                        step_target=step_target,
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
                        or response.data[0] != spec["finger_command"]
                    ):
                        raise RuntimeError("invalid microstep response")
                    record("ack", phase=frame_phase, receive_ns=time.perf_counter_ns(), data=list(response.data))

                period_ns = int(args.period_ms * 1e6)

                def observe(duration):
                    deadline = time.perf_counter_ns()
                    end = deadline + int(duration * 1e9)
                    last = None
                    while deadline < end:
                        time.sleep(max(0, (deadline - time.perf_counter_ns()) / 1e9))
                        last = positions()
                        deadline = max(deadline + period_ns, time.perf_counter_ns())
                    return last

                if args.start_delay_seconds:
                    until = time.perf_counter() + args.start_delay_seconds
                    while time.perf_counter() < until:
                        if any(abs(a - b) > 1 for a, b in zip(initial, positions(), strict=False)):
                            raise RuntimeError("hand changed position during start delay")
                        time.sleep(0.02)
                    health(full=False)

                phase = "step"
                command_frame(step_target, "step")
                observe(args.observe_seconds)
                health(full=False)

                phase = "restore"
                command_frame(baseline_code, "restore")
                observe(args.observe_seconds)
                health(full=True)

                metrics = parse_probe_log(log_rows)
                restored_steady = metrics["restored_steady_code"]
                other_final = {
                    axis: abs(metrics["coupling"][axis]["final_deviation_counts"])
                    for axis in ACTIVE_AXES
                    if axis != args.axis
                }
                max_other_final = max(other_final.values(), default=0)
                restored_ok = abs(restored_steady - baseline_code) <= args.restore_tolerance_counts
                others_ok = max_other_final <= args.restore_tolerance_counts
                state = "COMPLETE" if restored_ok and others_ok else "RESTORE_ERROR"
                record(
                    "result",
                    axis=args.axis,
                    initial_code=baseline_code,
                    baseline_code=baseline_code,
                    commanded_code=step_target,
                    target_code=step_target,
                    stepped_code=metrics["stepped_steady_code"],
                    stepped_steady_code=metrics["stepped_steady_code"],
                    restored_code=restored_steady,
                    restored_steady_code=restored_steady,
                    max_step_counts=max(
                        abs(codes[slot] - baseline_code) for p, _, codes in observations if p == "step"
                    ),
                    observed_delta_counts=metrics["observed_delta_counts"],
                    command_delta_counts=metrics["command_delta_counts"],
                    direction=metrics["direction"],
                    step_ss_error_counts=metrics["step_ss_error_counts"],
                    restore_ss_error_counts=metrics["restore_ss_error_counts"],
                    return_offset_counts=metrics["return_offset_counts"],
                    max_coupling_counts=metrics["max_coupling_counts"],
                    max_other_final_deviation_counts=max_other_final,
                    step_latency_first_change_ms=metrics["step"].get("latency_first_change_ms"),
                    step_latency_50_ms=metrics["step"].get("latency_50_ms"),
                    step_latency_90_ms=metrics["step"].get("latency_90_ms"),
                    step_latency_reach_minus1_ms=metrics["step"].get("latency_reach_minus1_ms"),
                    step_settle_within_1_ms=metrics["step"].get("settle_within_1_ms"),
                    restore_latency_first_change_ms=metrics["restore"].get("latency_first_change_ms"),
                    restore_latency_50_ms=metrics["restore"].get("latency_50_ms"),
                    restore_latency_90_ms=metrics["restore"].get("latency_90_ms"),
                    restore_latency_reach_minus1_ms=metrics["restore"].get("latency_reach_minus1_ms"),
                    restore_settle_within_1_ms=metrics["restore"].get("settle_within_1_ms"),
                    restore_ok=restored_ok,
                    other_axes_ok=others_ok,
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
            print(f"Probe stopped: {error}")
        summary = dict(
            state=state,
            axis=args.axis,
            counts=args.counts,
            sign=args.sign,
            motion_frames=target_count,
            position_samples=len(observations),
        )
        record("summary", **summary)
        print(json.dumps(summary, indent=2))
    if state != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
