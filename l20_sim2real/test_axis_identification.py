"""Offline tests for the 16-axis mapping, probe metrics and report builder."""

import unittest
from pathlib import Path
from unittest import mock

from .axis_map import (
    ACTIVE_AXES,
    ACTIVE_SLOTS,
    AXIS_SPECS,
    active_temperatures,
    build_finger_target_payload,
    build_serial_payload,
    crosscheck_serial,
    load_calibration,
    verify_calibration_slots,
)
from .axis_metrics import parse_probe_log
from .axis_report import build_report, render_markdown

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "l20_sim2real/l20_v11_left_provisional_calibration.json"
CONTRACT = ROOT / "l20_sim2real/bundle/contract.json"


class AxisMappingTests(unittest.TestCase):
    def test_sixteen_active_axes_and_slots_match_calibration(self):
        self.assertEqual(len(ACTIVE_AXES), 16)
        self.assertEqual(sorted(s["slot"] for s in AXIS_SPECS.values()), list(ACTIVE_SLOTS))
        self.assertTrue(verify_calibration_slots(load_calibration(CALIBRATION)))
        for finger_index, finger in enumerate(("thumb", "index", "middle", "ring", "little")):
            axes = [a for a, s in AXIS_SPECS.items() if s["finger"] == finger]
            expected = 4 if finger == "thumb" else 3
            self.assertEqual(len(axes), expected)
            self.assertTrue(all(AXIS_SPECS[a]["finger_index"] == finger_index for a in axes))
            self.assertTrue(all(0x41 + finger_index == AXIS_SPECS[a]["finger_command"] for a in axes))

    def test_serial_payload_changes_only_selected_byte(self):
        for axis in ACTIVE_AXES:
            spec = AXIS_SPECS[axis]
            baseline = [90, 91, 92, 93, 94, 95]
            target = 84
            payload = build_serial_payload(axis, baseline, target)
            self.assertEqual(len(payload), 7)
            self.assertEqual(payload[0], spec["finger_command"])
            differences = [i for i, (a, b) in enumerate(zip(baseline, payload[1:], strict=False)) if a != b]
            self.assertEqual(differences, [spec["serial_index"]])
            self.assertEqual(payload[1 + spec["serial_index"]], target)
        with self.assertRaises(ValueError):
            build_serial_payload("unknown", [0] * 6, 1)
        with self.assertRaises(ValueError):
            build_serial_payload("index_pip", [0] * 5, 1)
        with self.assertRaises(ValueError):
            build_serial_payload("index_pip", [0] * 6, 256)

    def test_serial_crosscheck_uses_protocol_field_order(self):
        # Thumb serial: [yaw, roll, root1, res, res, tip]
        # Feedback: slot 5=yaw, slot 0=roll, slot 10=root1, slot 15=tip.
        codes = [251, 0, 0, 0, 0] + [255, 100, 101, 100, 100] + [255, 252, 254, 254, 254] + [254, 252, 254, 254, 255]
        thumb_serial = [255, 251, 255, 0, 0, 254]
        result = crosscheck_serial("thumb_cmc_yaw", thumb_serial, codes)
        self.assertTrue(result["ok"])
        self.assertEqual(result["max_difference"], 0)
        broken = list(thumb_serial)
        broken[1] += 2
        self.assertFalse(crosscheck_serial("thumb_cmc_yaw", broken, codes)["ok"])
        # Index serial: [yaw, reserved, root1, res, res, tip]
        index_serial = [100, 0, 252, 0, 0, 252]
        self.assertTrue(crosscheck_serial("index_pip", index_serial, codes)["ok"])
        self.assertTrue(crosscheck_serial("index_mcp_pitch", index_serial, codes)["ok"])
        self.assertTrue(crosscheck_serial("index_mcp_roll", index_serial, codes)["ok"])

    def test_verified_open_baseline_serial_frames(self):
        baseline = load_calibration(ROOT / "l20_sim2real/l20_v11_left_verified_open_baseline.json")
        original = baseline["original_feedback_codes20"]
        command = baseline["command_codes20"]
        expected = baseline["expected_feedback_codes20"]
        self.assertEqual(baseline["codes20"], original)
        for codes in (original, command, expected):
            self.assertEqual(len(codes), 20)
            self.assertEqual(codes[1:5], [0, 0, 0, 0])
        for finger_index, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            payload = build_finger_target_payload(finger_index, command)
            self.assertEqual(list(payload[1:]), baseline["serial_frames_by_finger"][finger])
        for axis, spec in AXIS_SPECS.items():
            slot = spec["slot"]
            self.assertEqual(baseline["active_axis_codes"][axis], original[slot])
            self.assertEqual(baseline["command_axis_codes"][axis], command[slot])
            self.assertEqual(baseline["expected_feedback_axis_codes"][axis], expected[slot])
            low, high = spec["baseline_window"]
            self.assertTrue(low <= expected[slot] <= high)
            low, high = spec["target_bounds"]
            self.assertTrue(low <= command[slot] <= high)

    def test_active_temperature_mapping(self):
        groups = [
            [53, 0, 0, 0, 0],
            [41, 39, 39, 39, 39],
            [49, 39, 39, 39, 39],
            [47, 39, 39, 39, 38],
        ]
        temps = active_temperatures(groups)
        self.assertEqual(temps["thumb_cmc_yaw"], 53)
        self.assertEqual(temps["thumb_cmc_roll"], 41)
        self.assertEqual(temps["thumb_cmc_pitch"], 49)
        self.assertEqual(temps["thumb_mcp"], 47)
        self.assertEqual(temps["index_mcp_roll"], 39)
        self.assertEqual(temps["index_pip"], 39)
        self.assertEqual(temps["pinky_pip"], 38)
        self.assertEqual(len(temps), 16)


def _synthetic_probe_rows():
    rows = []
    rows.append(
        dict(
            type="manifest",
            test_axis="index_pip",
            axis="index_pip",
            relative_code=-5,
            counts=5,
            sign=-1,
            supervised=True,
            calibration_id="synthetic",
            calibration_status="provisional",
        )
    )
    codes = [251, 0, 0, 0, 0, 255, 100, 101, 100, 100, 255, 252, 254, 254, 254, 254, 252, 254, 254, 255]
    rows.append(
        dict(
            type="baseline",
            axis="index_pip",
            baseline_code=254,
            step_target=249,
            target_code=249,
            serial=[100, 0, 254, 0, 0, 254],
        )
    )
    rows.append(dict(type="serial_crosscheck", max_difference=0, ok=True, checks=[]))
    base = 1_000_000_000
    rows.append(dict(type="target", phase="step", sent_ns=base, target_code=249, data=[0x42, 100, 0, 254, 0, 0, 249]))
    step_codes = [254, 254, 253, 251, 250, 249, 248, 248]
    step_delay = [2, 22, 42, 62, 82, 102, 122, 142]
    for i, (code, delay_ms) in enumerate(zip(step_codes, step_delay, strict=False)):
        c = list(codes)
        c[16] = code
        c[11] = 252 + (1 if i >= 2 else 0)  # one-count coupling on index root
        stamp = base + delay_ms * 1_000_000
        rows.append(dict(type="positions", phase="step", stamp_ns=stamp, group_receive_ns=[stamp] * 4, codes=c))
    restore_sent = base + 300_000_000
    rows.append(
        dict(type="target", phase="restore", sent_ns=restore_sent, target_code=254, data=[0x42, 100, 0, 254, 0, 0, 254])
    )
    restore_codes = [248, 250, 252, 253, 253, 253]
    restore_delay = [20, 40, 60, 80, 100, 120]
    for code, delay_ms in zip(restore_codes, restore_delay, strict=False):
        c = list(codes)
        c[16] = code
        c[11] = 252 + (1 if code >= 250 else 0)
        stamp = restore_sent + delay_ms * 1_000_000
        rows.append(dict(type="positions", phase="restore", stamp_ns=stamp, group_receive_ns=[stamp] * 4, codes=c))
    for code, values in [
        (0x19, [0, 0, 0, 0, 0]),
        (0x1A, [0, 0, 0, 0, 0]),
        (0x1B, [0, 0, 0, 0, 0]),
        (0x1E, [0, 0, 0, 0, 0]),
        (0x21, [48, 0, 0, 0, 0]),
        (0x22, [39, 38, 38, 38, 38]),
        (0x23, [44, 38, 38, 38, 38]),
        (0x26, [43, 38, 38, 38, 38]),
        (0x11, [20, 0, 0, 0, 0]),
        (0x12, [0, 0, 0, 0, 0]),
        (0x13, [0, 0, 0, 0, 0]),
        (0x16, [0, 0, 0, 0, 0]),
    ]:
        rows.append(
            dict(
                type="read",
                phase="preflight",
                command=code,
                sent_ns=base - 1000,
                receive_ns=base - 500,
                data=[code, *values],
            )
        )
    rows.append(dict(type="summary", state="COMPLETE", motion_frames=2, position_samples=14))
    return rows


class MetricsAndReportTests(unittest.TestCase):
    def test_probe_metrics_on_synthetic_step(self):
        metrics = parse_probe_log(_synthetic_probe_rows())
        self.assertEqual(metrics["axis"], "index_pip")
        self.assertEqual(metrics["baseline_code"], 254)
        self.assertEqual(metrics["step_target"], 249)
        self.assertEqual(metrics["stepped_steady_code"], 248)
        self.assertEqual(metrics["restored_steady_code"], 253)
        self.assertEqual(metrics["observed_delta_counts"], -6)
        self.assertEqual(metrics["direction"], "consistent")
        self.assertEqual(metrics["step_ss_error_counts"], -1)
        self.assertEqual(metrics["return_offset_counts"], -1)
        self.assertEqual(metrics["max_coupling_counts"], 1)
        self.assertEqual(metrics["step"]["latency_first_change_ms"], 42.0)
        self.assertEqual(metrics["step"]["latency_reach_minus1_ms"], 82.0)
        self.assertEqual(metrics["health"]["max_active_temperature_c"], 48)
        self.assertFalse(metrics["health"]["active_fault_nonzero"])
        self.assertEqual(metrics["state"], "COMPLETE")

    def test_report_builder_keeps_angle_status_provisional(self):
        rows = _synthetic_probe_rows()
        metrics = parse_probe_log(rows)
        with mock.patch("l20_sim2real.axis_report.load_probe_log", return_value=metrics):
            report = build_report([Path("synthetic.jsonl")], CALIBRATION, CONTRACT)
        self.assertEqual(report["measured_axes"], ["index_pip"])
        self.assertFalse(report["actual_angles_measured"])
        self.assertEqual(report["calibration_status"], "provisional_linear_sim_range")
        self.assertEqual(len(report["axis_mapping"]), 16)
        self.assertTrue(report["all_tests_complete"])
        self.assertIn("manufacturer_nominal", report["provenance_layers"])
        self.assertIn("user_confirmed", report["provenance_layers"])
        self.assertIn("simulation_estimate", report["provenance_layers"])
        self.assertIn("measured_code_response", report["provenance_layers"])
        markdown = render_markdown(report)
        self.assertIn("实测真实角度：**否**", markdown)
        self.assertIn("`index_pip`", markdown)


if __name__ == "__main__":
    unittest.main()
