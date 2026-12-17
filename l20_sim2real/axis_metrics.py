"""Compute per-axis identification metrics from sdk_axis_probe JSONL logs.

Only encoder-code responses are measured here. No code value is converted to a
real physical angle: that requires an independent angle measurement.
"""

from __future__ import annotations

from statistics import median

from .axis_map import ACTIVE_AXES, AXIS_SPECS

FAULT_CODES = (0x19, 0x1A, 0x1B, 0x1E)
TEMP_CODES = (0x21, 0x22, 0x23, 0x26)
CURRENT_CODES = (0x11, 0x12, 0x13, 0x16)


def _ms(ns):
    return None if ns is None else ns / 1e6


def _safe_median(values):
    values = [float(v) for v in values]
    return float(median(values)) if values else None


def _steady_window(samples, steady_ms=200.0):
    """Return tail samples: last 200 ms, capped to the final quarter."""
    if not samples:
        return []
    duration_ms = (samples[-1][0] - samples[0][0]) / 1e6
    window_ms = min(steady_ms, max(0.25 * duration_ms, 20.0))
    threshold = samples[-1][0] - int(window_ms * 1e6)
    window = [s for s in samples if s[0] >= threshold]
    if len(window) < 3:
        window = samples[-3:]
    return window


def _row_stamp(row, group_index):
    stamps = row.get("group_receive_ns")
    if stamps and len(stamps) == 4:
        return int(stamps[group_index])
    return int(row["stamp_ns"])


def _steady_rows(sample_rows, group_index, steady_ms=200.0):
    if not sample_rows:
        return []
    stamps = [_row_stamp(r, group_index) for r in sample_rows]
    duration_ms = (max(stamps) - min(stamps)) / 1e6
    window_ms = min(steady_ms, max(0.25 * duration_ms, 20.0))
    threshold = max(stamps) - int(window_ms * 1e6)
    chosen = [
        row for row, stamp in zip(sample_rows, stamps) if stamp >= threshold
    ]
    if len(chosen) < 3:
        chosen = sample_rows[-3:]
    return chosen


def _settle_time_ms(samples, sent_ns, steady_code, band=1):
    """Time until feedback stays within ``band`` counts of the steady code."""
    if not samples:
        return None
    last_outside = -1
    for i, (t, code) in enumerate(samples):
        if abs(code - steady_code) > band:
            last_outside = i
    if last_outside + 1 >= len(samples):
        return None
    settle_ns = samples[last_outside + 1][0]
    return _ms(settle_ns - sent_ns)


def _latency_metrics(samples, sent_ns, start_code, target_code, steady_code):
    direction = 1 if target_code > start_code else -1 if target_code < start_code else 0
    amplitude = abs(target_code - start_code)
    result = dict(
        start_code=start_code,
        target_code=target_code,
        amplitude_counts=amplitude,
        steady_code=steady_code,
        steady_error_counts=None if steady_code is None else steady_code - target_code,
    )
    if not samples or amplitude == 0:
        return result
    progress = [(t, direction * (code - start_code), code) for t, code in samples]

    def first(predicate):
        for t, value, code in progress:
            if predicate(value, code):
                return _ms(t - sent_ns)
        return None

    result.update(
        latency_first_change_ms=first(lambda p, c: p >= 1),
        latency_25_ms=first(lambda p, c: p >= 0.25 * amplitude),
        latency_50_ms=first(lambda p, c: p >= 0.50 * amplitude),
        latency_75_ms=first(lambda p, c: p >= 0.75 * amplitude),
        latency_90_ms=first(lambda p, c: p >= 0.90 * amplitude),
        latency_reach_minus1_ms=first(lambda p, c: p >= amplitude - 1),
        latency_reach_exact_ms=first(lambda p, c: p >= amplitude),
        settle_within_1_ms=_settle_time_ms(samples, sent_ns, steady_code, 1),
        settle_within_2_ms=_settle_time_ms(samples, sent_ns, steady_code, 2),
        max_progress_counts=max(p for _, p, _ in progress),
        opposite_excursion_counts=max(0.0, max(-p for _, p, _ in progress)),
        overshoot_beyond_target_counts=max(
            0.0, max(direction * (code - target_code) for _, _, code in progress)
        ),
        num_samples=len(samples),
    )
    return result


def parse_probe_log(rows):
    """Parse a probe log (new or legacy index-tip format) into raw series."""
    manifest = next((r for r in rows if r.get("type") == "manifest"), {})
    axis = manifest.get("test_axis") or manifest.get("axis") or "index_pip"
    if axis not in AXIS_SPECS:
        raise ValueError(f"unknown axis in log: {axis}")
    spec = AXIS_SPECS[axis]
    slot = spec["slot"]
    group_index = spec["position_group_index"]
    target_rows = {
        r["phase"]: r for r in rows
        if r.get("type") == "target" and r.get("phase") in ("step", "restore")
    }
    if "step" not in target_rows or "restore" not in target_rows:
        raise ValueError("log lacks step/restore target frames")
    baseline_row = next((r for r in rows if r.get("type") == "baseline"), {})
    positions = [r for r in rows if r.get("type") == "positions"]
    initial_row = next((r for r in positions if r.get("phase") == "preflight"), None)
    if initial_row is None and positions:
        initial_row = positions[0]
    if initial_row is None:
        raise ValueError("log lacks position feedback")

    baseline_code = baseline_row.get("baseline_code")
    if baseline_code is None:
        baseline_code = baseline_row.get("tip_code")
    if baseline_code is None:
        baseline_code = initial_row["codes"][slot]
    baseline_code = int(baseline_code)
    step_target = baseline_row.get("step_target")
    if step_target is None:
        step_row = target_rows["step"]
        if "target_code" in step_row:
            step_target = step_row["target_code"]
        else:
            step_target = step_row["data"][1 + spec["serial_index"]]
    step_target = int(step_target)

    def samples_for(phase, sent_ns):
        selected = []
        for row in positions:
            if row.get("phase") != phase:
                continue
            stamps = row.get("group_receive_ns")
            if stamps and len(stamps) == 4:
                stamp = int(stamps[group_index])
            else:
                stamp = int(row["stamp_ns"])
            if sent_ns is not None and stamp < sent_ns:
                continue
            selected.append((stamp, int(row["codes"][slot]), row))
        selected.sort(key=lambda item: item[0])
        return selected

    step_sent = int(target_rows["step"]["sent_ns"])
    restore_sent = int(target_rows["restore"]["sent_ns"])
    step_samples = samples_for("step", step_sent)
    restore_samples = samples_for("restore", restore_sent)
    if not step_samples or not restore_samples:
        raise ValueError("log lacks step or restore feedback samples")

    step_pairs = [(t, c) for t, c, _ in step_samples]
    restore_pairs = [(t, c) for t, c, _ in restore_samples]
    step_steady_code = _safe_median([c for _, c in _steady_window(step_pairs)])
    restore_steady_code = _safe_median([c for _, c in _steady_window(restore_pairs)])
    step_steady_code = int(round(step_steady_code))
    restore_steady_code = int(round(restore_steady_code))

    initial_codes = list(initial_row["codes"])
    step_rows = [r for _, _, r in step_samples]
    restore_rows = [r for _, _, r in restore_samples]

    def steady_codes(sample_rows, steady_ms=200.0):
        return [list(r["codes"]) for r in _steady_rows(sample_rows, group_index, steady_ms)]

    step_steady_codes = steady_codes(step_rows)
    restore_steady_codes = steady_codes(restore_rows)

    def median_codes(list_of_codes):
        if not list_of_codes:
            return list(initial_codes)
        return [int(round(median([c[i] for c in list_of_codes]))) for i in range(20)]

    step_steady_all = median_codes(step_steady_codes)
    restore_steady_all = median_codes(restore_steady_codes)

    coupling = {}
    max_coupling = 0
    for other_axis in ACTIVE_AXES:
        if other_axis == axis:
            continue
        j = AXIS_SPECS[other_axis]["slot"]
        deviations = [
            int(codes[j]) - int(initial_codes[j])
            for codes in [r["codes"] for r in step_rows + restore_rows]
        ]
        max_dev = max((abs(d) for d in deviations), default=0)
        final_dev = int(restore_steady_all[j]) - int(initial_codes[j])
        coupling[other_axis] = dict(
            slot=j,
            initial=initial_codes[j],
            max_abs_deviation_counts=max_dev,
            final_deviation_counts=final_dev,
            max_signed_deviation_counts=(max(deviations, key=abs) if deviations else 0),
        )
        max_coupling = max(max_coupling, max_dev)

    last_codes_by_command = {}
    for row in rows:
        if row.get("type") == "read":
            last_codes_by_command[int(row["command"])] = list(row["data"][1:])
        elif row.get("type") == "health":
            for command_hex, values in row.get("values", {}).items():
                last_codes_by_command[int(command_hex, 16)] = list(values)

    faults = {
        f"0x{code:02X}": last_codes_by_command.get(code)
        for code in FAULT_CODES
    }
    active_fault_nonzero = False
    for code, values in faults.items():
        if values is None:
            continue
        if code == "0x19":
            active_fault_nonzero |= bool(values[0])
        else:
            active_fault_nonzero |= any(values)
    temperatures = {f"0x{code:02X}": last_codes_by_command.get(code) for code in TEMP_CODES}
    current = {f"0x{code:02X}": last_codes_by_command.get(code) for code in CURRENT_CODES}
    temp_groups = [temperatures.get(f"0x{code:02X}") for code in TEMP_CODES]
    active_temps = {}
    if all(isinstance(g, list) and len(g) == 5 for g in temp_groups):
        for ax, sp in AXIS_SPECS.items():
            active_temps[ax] = int(temp_groups[sp["position_group_index"]][sp["group_index"]])

    step_metrics = _latency_metrics(
        step_pairs, step_sent, baseline_code, step_target, step_steady_code
    )
    restore_metrics = _latency_metrics(
        restore_pairs,
        restore_sent,
        step_steady_code,
        baseline_code,
        restore_steady_code,
    )

    command_delta = step_target - baseline_code
    observed_delta = step_steady_code - baseline_code
    direction = (
        "consistent" if command_delta * observed_delta > 0 else
        "opposite" if command_delta * observed_delta < 0 else
        "no_observed_motion"
    )

    summary = next((r for r in rows if r.get("type") == "summary"), {})
    serial_crosscheck = next((r for r in rows if r.get("type") == "serial_crosscheck"), {})
    start_stamp_ns = min(
        (int(r["sent_ns"]) for r in rows if r.get("type") == "read" and "sent_ns" in r),
        default=None,
    )
    return dict(
        axis=axis,
        slot=slot,
        spec=spec,
        manifest=manifest,
        baseline_code=baseline_code,
        step_target=step_target,
        command_delta_counts=command_delta,
        stepped_steady_code=step_steady_code,
        observed_delta_counts=observed_delta,
        response_gain=None if command_delta == 0 else observed_delta / command_delta,
        direction=direction,
        restored_steady_code=restore_steady_code,
        return_offset_counts=restore_steady_code - baseline_code,
        step_ss_error_counts=step_metrics["steady_error_counts"],
        restore_ss_error_counts=restore_metrics["steady_error_counts"],
        step=step_metrics,
        restore=restore_metrics,
        coupling=coupling,
        max_coupling_counts=max_coupling,
        health=dict(
            active_fault_nonzero=active_fault_nonzero,
            faults=faults,
            temperatures=temperatures,
            active_temperatures=active_temps,
            max_active_temperature_c=max(active_temps.values()) if active_temps else None,
            current=current,
        ),
        state=summary.get("state"),
        motion_frames=summary.get("motion_frames"),
        position_samples=summary.get("position_samples"),
        start_stamp_ns=start_stamp_ns,
        step_sent_ns=step_sent,
        restore_sent_ns=restore_sent,
        restore_delay_ms=_ms(restore_sent - step_sent),
        serial_crosscheck=serial_crosscheck,
        baseline_codes=initial_codes,
        step_steady_codes=step_steady_all,
        restore_steady_codes=restore_steady_all,
    )


def load_probe_log(path):
    import json
    from pathlib import Path
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return parse_probe_log(rows)


def summarize_axis(measurements):
    """Aggregate one or more probe measurements for the same axis."""
    if not measurements:
        return None
    latest = measurements[-1]
    metrics = latest.copy()
    metrics.pop("spec", None)
    metrics["tests"] = [
        dict(
            baseline_code=m["baseline_code"],
            step_target=m["step_target"],
            stepped_steady_code=m["stepped_steady_code"],
            restored_steady_code=m["restored_steady_code"],
            observed_delta_counts=m["observed_delta_counts"],
            direction=m["direction"],
            step_latency_first_change_ms=m["step"].get("latency_first_change_ms"),
            step_latency_50_ms=m["step"].get("latency_50_ms"),
            step_latency_90_ms=m["step"].get("latency_90_ms"),
            step_latency_reach_minus1_ms=m["step"].get("latency_reach_minus1_ms"),
            step_settle_within_1_ms=m["step"].get("settle_within_1_ms"),
            restore_latency_first_change_ms=m["restore"].get("latency_first_change_ms"),
            restore_latency_50_ms=m["restore"].get("latency_50_ms"),
            restore_latency_90_ms=m["restore"].get("latency_90_ms"),
            restore_latency_reach_minus1_ms=m["restore"].get("latency_reach_minus1_ms"),
            restore_settle_within_1_ms=m["restore"].get("settle_within_1_ms"),
            step_ss_error_counts=m["step_ss_error_counts"],
            restore_ss_error_counts=m["restore_ss_error_counts"],
            return_offset_counts=m["return_offset_counts"],
            max_coupling_counts=m["max_coupling_counts"],
            state=m["state"],
        )
        for m in measurements
    ]
    return metrics
