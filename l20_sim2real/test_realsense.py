"""Offline tests for the RealSense profile/timing/observer adapter."""
import math
import unittest

import numpy as np

from . import observer
from .realsense_source import (
    choose_profile,
    fit_device_clock,
    frame_number_gaps,
    make_camera_yaml,
    ms_stats,
    opencv_distortion,
    parse_stream_spec,
)


class RealSenseAdapterTests(unittest.TestCase):
    def test_parse_stream_spec(self):
        self.assertEqual(parse_stream_spec("1280x720@30"),
                         {"width": 1280, "height": 720, "fps": 30})
        self.assertEqual(parse_stream_spec("640x480"),
                         {"width": 640, "height": 480, "fps": None})
        with self.assertRaises(ValueError):
            parse_stream_spec("bad")

    def test_distortion_mapping(self):
        self.assertEqual(opencv_distortion("inverse_brown_conrady", [0] * 5)[0],
                         [0.0] * 5)
        self.assertTrue(opencv_distortion("inverse_brown_conrady", [0] * 5)[1])
        coeffs, ok, _ = opencv_distortion(
            "modified_brown_conrady", [0.1, 0.2, 0.3, 0.4, 0.5]
        )
        self.assertEqual(coeffs, [0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertTrue(ok)
        coeffs, ok, note = opencv_distortion(
            "inverse_brown_conrady", [0.1, 0.2, 0.3, 0.4, 0.5]
        )
        self.assertIsNone(coeffs)
        self.assertFalse(ok)
        self.assertIn("rectification", note)

    def test_choose_profile_prefers_requested_and_fallback(self):
        records = []
        for width, height, fps, fmt in [
            (1280, 720, 15, "bgr8"),
            (640, 480, 30, "bgr8"),
            (640, 480, 30, "yuyv"),
        ]:
            records.append(({"stream": "color", "width": width, "height": height,
                             "fps": fps, "format": fmt}, None))
        rec, _ = choose_profile(records, "color", {"width": 1280, "height": 720,
                                                   "fps": 15})
        self.assertEqual(rec["width"], 1280)
        rec, _ = choose_profile(records, "color", {"width": 640, "height": 480,
                                                   "fps": 30})
        self.assertEqual(rec["format"], "bgr8")

    def test_frame_number_gaps(self):
        result = frame_number_gaps([1, 2, 3, 6, 7])
        self.assertEqual(result["gaps"], 1)
        self.assertEqual(result["missing_frames"], 2)
        self.assertEqual(result["non_monotonic"], 0)

    def test_fit_device_clock_with_epoch_sized_timestamps(self):
        device_ms = 1797502751401.0 + np.arange(10) * 33.333333
        host_ns = 1.22e13 + (device_ms - device_ms[0]) * 1e6
        rows = [
            {"arrival_ns": int(host_ns[i]),
             "color": {"timestamp_ms": float(device_ms[i])}}
            for i in range(10)
        ]
        fit = fit_device_clock(rows, "color")
        self.assertTrue(fit["available"])
        self.assertAlmostEqual(fit["slope_host_ns_per_device_ns"], 1.0, places=6)
        self.assertLess(fit["residual_ms"]["max"], 1e-3)
        self.assertAlmostEqual(fit["device_span_ms"], 300.0, places=3)

    def test_make_camera_yaml(self):
        selected = {"width": 640, "height": 480, "fps": 30, "format": "bgr8"}
        intrinsics = {
            "fx": 605.9, "fy": 605.5, "cx": 326.0, "cy": 240.8,
            "opencv_dist_coeffs": [0.0] * 5,
        }
        cfg = make_camera_yaml(selected, intrinsics, {
            "exposure": {"value": 166.0}, "gain": {"value": 16.0},
        })
        self.assertEqual(cfg["sensor"], {"full_width": 640, "full_height": 480})
        self.assertEqual(cfg["roi"], {"offset_x": 0, "offset_y": 0,
                                      "width": 640, "height": 480})
        self.assertEqual(cfg["capture"]["frame_rate"], 30)
        self.assertEqual(cfg["capture"]["exposure_time"], 166.0)

    def test_realsense_message_fields(self):
        frame = {
            "wait_ms": 1.25,
            "color": {"timestamp_ms": 123.5, "timestamp_domain": "system_time",
                      "frame_number": 7, "metadata": {"actual_fps": 30}},
            "depth": {"timestamp_ms": 122.5, "timestamp_domain": "system_time",
                      "frame_number": 8, "metadata": {}},
            "depth_stats": {"valid_fraction": 0.5},
        }
        msg = observer._realsense_message_fields(frame, {"serial_number": "sn"})
        self.assertEqual(msg["device_serial"], "sn")
        self.assertEqual(msg["device_timestamp_ms"], 123.5)
        self.assertEqual(msg["device_timestamp_domain"], "system_time")
        self.assertEqual(msg["depth_frame_number"], 8)
        self.assertEqual(msg["depth_valid_fraction"], 0.5)

    def test_stats_edges(self):
        self.assertEqual(ms_stats([]), {})
        values = ms_stats([1.0, 2.0, 3.0])
        self.assertEqual(values["count"], 3)
        self.assertAlmostEqual(values["p50"], 2.0)


if __name__ == "__main__":
    unittest.main()
