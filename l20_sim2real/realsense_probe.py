"""Probe one RealSense D415: profiles, calibration data, timestamps and streams.

This tool is read-only with respect to the camera configuration: it starts a
temporary stream, records host/device timing and stream health, saves optional
sample frames and exits.  It does not access CAN or the L20 hand.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

from .realsense_source import (
    RealSenseCapture,
    RealSenseError,
    RealSenseUnavailable,
    device_info,
    import_rs,
    intrinsics_report,
    make_camera_yaml,
    read_sensor_options,
    rs_version,
    sensor_name,
    sensor_profiles,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def enumerate_report(rs):
    devices = list(rs.context().query_devices())
    report = {
        "schema": "l20_realsense_probe_devices:1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "pyrealsense2_version": rs_version(),
        "device_count": len(devices),
        "devices": [],
    }
    for index, device in enumerate(devices):
        info = device_info(device)
        sensors = []
        for sensor_index, sensor in enumerate(device.query_sensors()):
            records_with_profiles = sensor_profiles(sensor)
            records = [record for record, _ in records_with_profiles]
            intrinsics_by_profile = {}
            for record, video in records_with_profiles:
                key = f"{record['stream']}:{record['width']}x{record['height']}@{record['fps']}"
                if key not in intrinsics_by_profile:
                    intrinsics_by_profile[key] = intrinsics_report(video)
            sensors.append(
                {
                    "index": sensor_index,
                    "name": sensor_name(sensor, sensor_index),
                    "is_color_sensor": bool(sensor.is_color_sensor()),
                    "is_depth_sensor": bool(sensor.is_depth_sensor()),
                    "supported_profiles": records,
                    "intrinsics_by_profile": intrinsics_by_profile,
                    "sensor_options_prestart": read_sensor_options(sensor),
                }
            )
        report["devices"].append(
            {
                "index": index,
                "info": info,
                "sensors": sensors,
            }
        )
    return report


def _row_for_json(row):
    # Never persist large arrays in the per-frame JSONL.
    return {k: v for k, v in row.items() if k not in ("depth_raw",)}


def save_depth_visual(depth_raw, path):
    arr = np.asarray(depth_raw)
    nonzero = arr[arr > 0]
    if nonzero.size:
        lo, hi = np.percentile(nonzero, [2, 98])
        if hi <= lo:
            hi = lo + 1.0
        vis = np.clip((arr.astype(np.float32) - lo) / (hi - lo), 0, 1)
        vis[arr == 0] = 0
        vis = (vis * 255).astype(np.uint8)
    else:
        vis = np.zeros(arr.shape, np.uint8)
    cv2.imwrite(str(path), cv2.applyColorMap(vis, cv2.COLORMAP_TURBO))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--serial", default=None, help="device serial number (default: first enumerated device)")
    ap.add_argument("--color-spec", default=None, help="color profile WxH@FPS (default: 1280x720@30 if available)")
    ap.add_argument(
        "--depth-spec", default=None, help="depth profile WxH@FPS (default: same WxH@FPS as color if available)"
    )
    ap.add_argument(
        "--no-depth", action="store_true", help="capture/verify color only (not recommended for the first test)"
    )
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--timeout-ms", type=int, default=5000)
    ap.add_argument("--save-frames", type=int, default=2)
    ap.add_argument(
        "--profiles-only",
        action="store_true",
        help="only enumerate device profiles/intrinsics/options; do not open a stream",
    )
    ap.add_argument("--force", action="store_true", help="overwrite an existing probe.json in output-dir")
    args = ap.parse_args(argv)
    if args.seconds <= 0 or args.timeout_ms <= 0 or args.save_frames < 0:
        ap.error("--seconds and --timeout-ms must be positive; --save-frames must be >= 0")
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_path = out_dir / "probe.json"
    if probe_path.exists() and not args.force:
        ap.error(f"{probe_path} exists; choose a new output directory or pass --force")

    started_wall = time.time_ns()
    report = {
        "schema": "l20_realsense_probe:1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "started_host_ns": time.perf_counter_ns(),
        "started_wall_ns": started_wall,
        "host_clock": "host perf_counter_ns",
        "output_dir": str(out_dir.resolve()),
    }
    try:
        rs = import_rs()
        devices_report = enumerate_report(rs)
        _write_json(out_dir / "profiles.json", devices_report)
        report["devices"] = devices_report
        if devices_report["device_count"] == 0:
            report["status"] = "no_device"
            report["checks"] = {"device_enumerated": False}
            _write_json(probe_path, report)
            print(json.dumps({"status": "no_device", "probe": str(probe_path.resolve())}, indent=2))
            return 1
        if args.profiles_only:
            report["status"] = "profiles_only"
            report["checks"] = {"device_enumerated": True}
            report["artifacts"] = {
                "profiles": str((out_dir / "profiles.json").resolve()),
            }
            _write_json(probe_path, report)
            print(
                json.dumps(
                    {
                        "status": "profiles_only",
                        "device_count": devices_report["device_count"],
                        "devices": [
                            {
                                "index": d["index"],
                                "info": d["info"],
                                "sensors": [
                                    {
                                        "name": s["name"],
                                        "is_color_sensor": s["is_color_sensor"],
                                        "is_depth_sensor": s["is_depth_sensor"],
                                        "profile_count": len(s["supported_profiles"]),
                                        "intrinsics_profile_count": len(s["intrinsics_by_profile"]),
                                    }
                                    for s in d["sensors"]
                                ],
                            }
                            for d in devices_report["devices"]
                        ],
                        "profiles": report["artifacts"]["profiles"],
                        "probe": str(probe_path.resolve()),
                    },
                    indent=2,
                )
            )
            return 0
        capture = RealSenseCapture(
            serial=args.serial,
            color_stream=args.color_spec,
            depth=not args.no_depth,
            depth_stream=args.depth_spec,
            timeout_ms=args.timeout_ms,
            pixel_stats=True,
        )
    except (RealSenseUnavailable, RealSenseError, ValueError) as exc:
        report["status"] = "setup_failed"
        report["error"] = str(exc)
        _write_json(probe_path, report)
        print(json.dumps({"status": "setup_failed", "error": str(exc), "probe": str(probe_path.resolve())}, indent=2))
        return 1

    saved_frames = []
    closed = False
    try:
        selected = capture.describe()
        report["selected"] = selected
        camera_cfg = make_camera_yaml(
            capture.selected_color,
            capture.color_intrinsics,
            capture.color_poststart_options,
        )
        report["camera_config_yaml"] = camera_cfg
        if camera_cfg is not None:
            yaml_path = out_dir / (
                f"camera_{capture.selected_color['width']}x"
                f"{capture.selected_color['height']}@"
                f"{capture.selected_color['fps']}.yaml"
            )
            yaml_path.write_text(yaml.safe_dump(camera_cfg, sort_keys=False), encoding="utf-8")
            report["camera_config_path"] = str(yaml_path.resolve())
        else:
            report["camera_config_path"] = None
            report["camera_config_warning"] = (
                "OpenCV-compatible distortion coefficients unavailable; raw "
                "intrinsics/distortion retained in profiles.json and selected.json"
            )
        _write_json(out_dir / "selected.json", selected)

        start_ns = time.perf_counter_ns()
        end_wall_ns = start_ns + int(args.seconds * 1e9)
        rows = []
        loop_errors = []
        while True:
            remaining_ms = (end_wall_ns - time.perf_counter_ns()) / 1e6
            if remaining_ms <= 0:
                break
            frame = capture.read(
                keep_arrays=len(saved_frames) < args.save_frames,
                timeout_ms=min(args.timeout_ms, max(1, int(remaining_ms))),
            )
            if frame is None:
                loop_errors.append(
                    {
                        "host_ns": time.perf_counter_ns(),
                        "error": capture.last_error,
                    }
                )
                if time.perf_counter_ns() >= end_wall_ns or capture.timeouts >= 3 or capture.bad_framesets >= 3:
                    break
                continue
            row = {
                "seq": frame["seq"],
                "arrival_ns": frame["arrival_ns"],
                "arrival_wall_ns": frame.get("arrival_wall_ns"),
                "grab_start_ns": frame["grab_start_ns"],
                "wait_ms": frame["wait_ms"],
                "color": frame["color"],
                "depth": frame["depth"],
                "color_stats": frame["color_stats"],
                "depth_stats": {k: v for k, v in (frame["depth_stats"] or {}).items() if k != "raw_array"} or None,
            }
            rows.append(row)
            if len(saved_frames) < args.save_frames:
                saved_frames.append(
                    {
                        "seq": frame["seq"],
                        "bgr": frame["bgr"],
                        "depth_raw": frame.get("depth_raw"),
                    }
                )
        capture.end_ns = time.perf_counter_ns()
        summary = capture.summary()
        timing_rows = list(capture._rows)
    except Exception as exc:
        report["status"] = "capture_failed"
        report["error"] = repr(exc)
        _write_json(probe_path, report)
        print(
            json.dumps({"status": "capture_failed", "error": repr(exc), "probe": str(probe_path.resolve())}, indent=2)
        )
        capture.close()
        return 1
    finally:
        if not closed:
            capture.close()
            closed = True

    frames_path = out_dir / "frames.jsonl"
    with frames_path.open("w", encoding="utf-8") as f:
        for row in timing_rows:
            f.write(json.dumps(_row_for_json(row), allow_nan=False) + "\n")

    saved_paths = []
    for index, saved in enumerate(saved_frames, start=1):
        base = out_dir / f"frame_{index:06d}"
        color_path = base.with_name(base.name + "_color.png")
        cv2.imwrite(str(color_path), saved["bgr"])
        entry = {"color_png": str(color_path.resolve()), "seq": saved["seq"]}
        if saved.get("depth_raw") is not None:
            depth_path = base.with_name(base.name + "_depth.npy")
            vis_path = base.with_name(base.name + "_depth_vis.png")
            np.save(depth_path, saved["depth_raw"])
            save_depth_visual(saved["depth_raw"], vis_path)
            entry.update(
                {
                    "depth_npy": str(depth_path.resolve()),
                    "depth_vis_png": str(vis_path.resolve()),
                }
            )
        saved_paths.append(entry)
    report["saved_frames"] = saved_paths

    summary["loop_errors"] = loop_errors
    summary["elapsed_capture_wall_s"] = (
        (capture.end_ns - capture.start_ns) / 1e9 if getattr(capture, "end_ns", None) is not None else None
    )
    color_stats = summary.get("color_stats") or {}
    depth_valid = summary.get("depth_valid_fraction") or {}
    depth_valid_mean = depth_valid.get("mean")
    requested_fps = float(summary["selected_color"]["fps"])
    actual_fps = summary.get("actual_fps")
    profile_fps_achieved = bool(
        actual_fps is not None and actual_fps >= 0.9 * requested_fps and summary["framesets"] > 1
    )
    nominal_interval_ms = 1000.0 / requested_fps
    arrival_p95 = (summary.get("arrival_intervals_ms") or {}).get("p95")
    no_large_arrival_gaps = bool(arrival_p95 is not None and arrival_p95 <= 2.0 * nominal_interval_ms + 5.0)
    color_fn = summary.get("color_frame_numbers") or {}
    depth_fn = summary.get("depth_frame_numbers") or {}
    checks = {
        "device_enumerated": True,
        "color_frames_received": summary["framesets"] > 0,
        "color_frames_not_flat": bool(
            summary["framesets"] > 0 and color_stats.get("flat_frames", 0) < summary["framesets"]
        ),
        "profile_fps_achieved": profile_fps_achieved,
        "no_large_arrival_gaps": no_large_arrival_gaps,
        "color_frame_numbers_contiguous": bool(
            summary["framesets"] > 1
            and color_fn.get("missing_frames", 0) == 0
            and color_fn.get("non_monotonic", 0) == 0
        ),
        "depth_stream_requested": bool(not args.no_depth),
        "depth_frames_received": (
            True if args.no_depth else summary["depth_frames"] == summary["framesets"] and summary["framesets"] > 0
        ),
        "depth_frame_numbers_contiguous": (
            True
            if args.no_depth
            else bool(
                summary["framesets"] > 1
                and depth_fn.get("missing_frames", 0) == 0
                and depth_fn.get("non_monotonic", 0) == 0
            )
        ),
        "depth_has_valid_pixels": (
            True if args.no_depth else bool(depth_valid_mean is not None and depth_valid_mean > 0)
        ),
        "no_timeouts": summary["timeouts"] == 0,
        "no_bad_framesets": summary["bad_framesets"] == 0,
    }
    status = "ok"
    failed_streams = not checks["color_frames_received"] or not checks["color_frames_not_flat"]
    if args.no_depth is False and not checks["depth_frames_received"]:
        failed_streams = True
    if failed_streams:
        status = "failed"
    elif not all(checks.values()):
        status = "degraded"

    report["checks"] = checks
    report["status"] = status
    report["timing"] = summary
    report["capture_latency"] = {
        "host_stamp": "host perf_counter_ns immediately after wait_for_frames returns; "
        "this is an upper bound on availability, not exposure time",
        "exposure_to_host": "not measured by this probe; needs an external LED/flash "
        "event or hardware trigger synchronized to the host clock",
        "wait_for_frames_ms": summary.get("wait_for_frames_ms"),
        "arrival_intervals_ms": summary.get("arrival_intervals_ms"),
        "device_to_host_clock_fit_color": summary.get("clock_fit_color"),
        "device_to_host_clock_fit_depth": summary.get("clock_fit_depth"),
        "host_wall_minus_system_timestamp_ms": summary.get("host_wall_minus_system_timestamp_ms"),
        "host_wall_minus_backend_timestamp_ms": summary.get("host_wall_minus_backend_timestamp_ms"),
        "note": "device clock origin and USB/SDK delivery pipeline are included in "
        "the fitted offset; residuals only measure jitter. If the timestamp "
        "domain is system_time, wall-minus-timestamp measures timestamp-to-host "
        "delivery at wait_for_frames return; it is not an exposure-midpoint or "
        "exposure-to-host latency measurement without an LED/trigger reference.",
    }
    report["artifacts"] = {
        "profiles": str((out_dir / "profiles.json").resolve()),
        "selected": str((out_dir / "selected.json").resolve()),
        "frames_jsonl": str(frames_path.resolve()),
        "camera_config_yaml": report.get("camera_config_path"),
    }
    _write_json(
        out_dir / "summary.json",
        {
            "status": status,
            "checks": checks,
            "timing": summary,
            "capture_latency": report["capture_latency"],
            "artifacts": report["artifacts"],
        },
    )
    _write_json(probe_path, report)
    print(
        json.dumps(
            {
                "status": status,
                "checks": checks,
                "device": capture.device_info,
                "selected_color": capture.selected_color,
                "selected_depth": capture.selected_depth,
                "color_intrinsics": capture.active_color_intrinsics,
                "depth_intrinsics": capture.active_depth_intrinsics,
                "depth_scale_m_per_unit": capture.depth_scale,
                "extrinsics": capture.extrinsics,
                "actual_fps": summary.get("actual_fps"),
                "framesets": summary.get("framesets"),
                "timeouts": summary.get("timeouts"),
                "bad_framesets": summary.get("bad_framesets"),
                "color_frame_numbers": summary.get("color_frame_numbers"),
                "depth_frame_numbers": summary.get("depth_frame_numbers"),
                "color_timestamp_domains": summary.get("color_timestamp_domains"),
                "depth_timestamp_domains": summary.get("depth_timestamp_domains"),
                "arrival_intervals_ms": summary.get("arrival_intervals_ms"),
                "wait_for_frames_ms": summary.get("wait_for_frames_ms"),
                "clock_fit_color": summary.get("clock_fit_color"),
                "host_wall_minus_system_timestamp_ms": summary.get("host_wall_minus_system_timestamp_ms"),
                "depth_valid_fraction": summary.get("depth_valid_fraction"),
                "artifacts": report["artifacts"],
                "probe": str(probe_path.resolve()),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if status == "ok" else (2 if status == "degraded" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
