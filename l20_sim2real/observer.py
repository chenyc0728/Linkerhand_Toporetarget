"""Timestamped, loopback-only observer using MJLab's pen detector.

Synthetic rendering is an offline test. Video and native OpenCV capture require
the user's calibration and fixed wrist tag. Intel RealSense capture uses
pyrealsense2 and records host wait-for-frames return times while preserving
device/hardware timestamps separately. Capture timestamps are host return
times and cannot establish exposure-to-policy latency on their own.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .core import sha256


def _realsense_message_fields(frame, device_info):
    color = frame.get("color") or {}
    extra = {
        "source": "realsense",
        "device_serial": (device_info or {}).get("serial_number"),
        "device_timestamp_ms": color.get("timestamp_ms"),
        "device_timestamp_domain": color.get("timestamp_domain"),
        "device_frame_number": color.get("frame_number"),
        "device_metadata": color.get("metadata", {}),
        "realsense_wait_ms": frame.get("wait_ms"),
    }
    depth = frame.get("depth")
    if depth:
        extra.update(
            {
                "depth_timestamp_ms": depth.get("timestamp_ms"),
                "depth_timestamp_domain": depth.get("timestamp_domain"),
                "depth_frame_number": depth.get("frame_number"),
                "depth_metadata": depth.get("metadata", {}),
            }
        )
    depth_stats = frame.get("depth_stats")
    if depth_stats:
        extra["depth_valid_fraction"] = depth_stats.get("valid_fraction")
    return extra


def main():
    import cv2
    import zmq

    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    baseline = root / "output/l20_sim2real/mjlab_641c836"
    ap.add_argument("--mjlab", type=Path, default=baseline if baseline.is_dir() else root.parent / "Linkerhand_mjlab")
    ap.add_argument("--source", choices=("synthetic", "video", "camera", "realsense"), default="synthetic")
    ap.add_argument("--video")
    ap.add_argument("--device", type=int)
    ap.add_argument(
        "--camera-backend",
        choices=("any", "msmf", "dshow"),
        default="any",
        help="OpenCV backend for --source camera; use dshow for D415 RGB on this Windows host",
    )
    ap.add_argument("--realsense-serial")
    ap.add_argument("--realsense-color", help="color stream profile WxH@FPS; default matches camera config")
    ap.add_argument(
        "--realsense-depth", action="store_true", help="also enable depth stream and record its timing/validity"
    )
    ap.add_argument("--realsense-depth-stream", help="depth stream profile WxH@FPS")
    ap.add_argument("--realsense-timeout-ms", type=int, default=5000)
    ap.add_argument(
        "--no-world-tag",
        action="store_true",
        help="bench only: publish poses in the camera frame instead of wrist-tag frame",
    )
    ap.add_argument("--camera-config", type=Path)
    ap.add_argument("--tag-layout", type=Path)
    ap.add_argument("--calibration-id")
    ap.add_argument("--port", type=int, default=15555)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--rate-hz", type=float, default=90)
    ap.add_argument("--world-frames", type=int, default=100)
    ap.add_argument("--min-faces", type=int, choices=(1, 2), default=2)
    ap.add_argument("--opencv-threads", type=int)
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    if (
        args.frames < 1
        or args.rate_hz <= 0
        or args.world_frames < 1
        or args.opencv_threads is not None
        and args.opencv_threads < 1
        or args.realsense_timeout_ms <= 0
    ):
        ap.error("positive frame count, frame rate, timeout and world samples required")
    if args.source != "synthetic" and not all((args.camera_config, args.tag_layout, args.calibration_id)):
        ap.error("real frames require actual camera calibration, tag layout and calibration ID")
    if args.source == "video" and not args.video or args.source == "camera" and args.device is None:
        ap.error("specify the video or camera device")
    if args.no_world_tag and args.source == "synthetic":
        ap.error("--no-world-tag is for real camera/video bench sources only")
    deploy = args.mjlab / "deploy/pen_spin"
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    sys.path.insert(0, str(deploy))
    from lib.camera_config import get_camera_matrix, get_dist_coeffs, load_camera_config
    from lib.math_utils import matrix_from_quat, quat_from_matrix
    from lib.pen_pose import PenPoseEstimator, PenTagLayout
    from scripts.pen_world_observer import WorldFrame, _detect_world_tag, _synthetic_frames

    cfg = load_camera_config(str(args.camera_config) if args.camera_config else None)
    layout = PenTagLayout(str(args.tag_layout) if args.tag_layout else None)
    K, dist = get_camera_matrix(cfg), get_dist_coeffs(cfg)
    estimator = PenPoseEstimator(K, dist, layout=layout, min_tags=2)
    world = WorldFrame(args.world_frames)
    cap = None
    rs_capture = None
    frames = None
    synthetic = args.source == "synthetic"
    if synthetic:
        frames = iter(_synthetic_frames(K, dist, args.rate_hz, layout))
        calibration_id = "synthetic-only"
    elif args.source == "realsense":
        from .realsense_source import RealSenseCapture

        color_spec = args.realsense_color
        if color_spec is None:
            sensor_cfg = cfg.get("sensor", {})
            if "full_width" not in sensor_cfg or "full_height" not in sensor_cfg:
                ap.error(
                    "RealSense capture without --realsense-color needs sensor.full_width/full_height in camera config"
                )
            color_spec = f"{int(sensor_cfg['full_width'])}x{int(sensor_cfg['full_height'])}"
            fps = (cfg.get("capture") or {}).get("frame_rate")
            if fps:
                color_spec += f"@{int(fps)}"
        rs_capture = RealSenseCapture(
            serial=args.realsense_serial,
            color_stream=color_spec,
            depth=args.realsense_depth,
            depth_stream=args.realsense_depth_stream,
            timeout_ms=args.realsense_timeout_ms,
        )
        selected = rs_capture.selected_color
        sensor_cfg = cfg.get("sensor", {})
        expected = (
            int(sensor_cfg.get("full_width", selected["width"])),
            int(sensor_cfg.get("full_height", selected["height"])),
        )
        if (selected["width"], selected["height"]) != expected:
            rs_capture.close()
            raise ValueError(
                f"camera config sensor size {expected} does not match selected RealSense "
                f"color profile {(selected['width'], selected['height'])}"
            )
        calibration_id = args.calibration_id
    else:
        if args.source == "camera":
            backend = {"any": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}[args.camera_backend]
            cap = cv2.VideoCapture(args.device, backend)
            if cap.isOpened():
                target_w = int((cfg.get("sensor") or {}).get("full_width", cfg["roi"]["width"]))
                target_h = int((cfg.get("sensor") or {}).get("full_height", cfg["roi"]["height"]))
                target_fps = (cfg.get("capture") or {}).get("frame_rate")
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(target_w))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(target_h))
                    if target_fps:
                        cap.set(cv2.CAP_PROP_FPS, float(target_fps))
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
        else:
            cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError("could not open capture source")
        calibration_id = args.calibration_id
    frame_name = "synthetic_camera" if synthetic else "camera" if args.no_world_tag else "wrist_tag"
    timestamp_source = "host_wait_return" if rs_capture is not None else "host_frame_return"

    context = zmq.Context.instance()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.SNDHWM, 1)
    publisher.setsockopt(zmq.CONFLATE, 1)
    publisher.bind(f"tcp://127.0.0.1:{args.port}")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    valid = captured = messages = 0
    latency, intervals = [], []
    center_errors, axis_errors = [], []
    solved_faces = {}
    last_valid = None
    consecutive_failures = 0
    stalled = False
    roi = cfg["roi"]
    sensor_w = int((cfg.get("sensor") or {}).get("full_width", roi["width"]))
    sensor_h = int((cfg.get("sensor") or {}).get("full_height", roi["height"]))
    try:
        with args.log.open("x", encoding="utf-8") as log:
            manifest = dict(
                type="manifest",
                source=args.source,
                calibration_id=calibration_id,
                layout_sha256=sha256(layout.path),
                clock="host_perf_counter_ns",
                camera_config_sha256=sha256(args.camera_config or deploy / "config/camera.yaml"),
                min_faces=args.min_faces,
                opencv_threads=cv2.getNumThreads(),
                observer_source=str(deploy.resolve()),
                estimator_sha256=sha256(deploy / "lib/pen_pose.py"),
                camera_backend=(args.camera_backend if args.source == "camera" else None),
                timestamp_source=timestamp_source,
                frame=frame_name,
                no_world_tag=bool(args.no_world_tag),
                realsense=rs_capture.describe() if rs_capture is not None else None,
            )
            log.write(json.dumps(manifest, allow_nan=False) + "\n")
            start = time.perf_counter_ns()
            for seq in range(args.frames):
                grab_start = time.perf_counter_ns()
                truth = None
                frame_extra = {}
                if rs_capture is not None:
                    frame = rs_capture.read()
                    if frame is None:
                        now = time.perf_counter_ns()
                        msg = dict(
                            type="camera",
                            seq=seq,
                            stamp_ns=now,
                            timestamp_source="host_timeout",
                            capture_start_ns=grab_start,
                            frame=frame_name,
                            basis="source_z",
                            calibration_id=calibration_id,
                            valid=False,
                            synthetic=False,
                            tags=0,
                            faces=0,
                            reproj_px=None,
                            reason="realsense_timeout",
                            error=rs_capture.last_error,
                        )
                        msg["publish_ns"] = time.perf_counter_ns()
                        publisher.send_json(msg)
                        log.write(json.dumps(msg, allow_nan=False) + "\n")
                        messages += 1
                        consecutive_failures += 1
                        if consecutive_failures >= 3:
                            stalled = True
                            break
                        continue
                    consecutive_failures = 0
                    grab_start = frame["grab_start_ns"]
                    full_gray = frame["gray"]
                    if full_gray.shape != (sensor_h, sensor_w):
                        raise ValueError(
                            f"RealSense gray shape {full_gray.shape} does not match "
                            f"camera config sensor {(sensor_h, sensor_w)}"
                        )
                    gray = full_gray[
                        roi["offset_y"] : roi["offset_y"] + roi["height"],
                        roi["offset_x"] : roi["offset_x"] + roi["width"],
                    ]
                    if gray.shape != (roi["height"], roi["width"]):
                        raise ValueError("RealSense ROI crop dimensions do not match camera calibration ROI")
                    capture_ns = frame["arrival_ns"]
                    frame_extra = _realsense_message_fields(frame, rs_capture.device_info)
                else:
                    if cap is None:
                        gray, truth = next(frames)
                    else:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                        if gray.shape != (roi["height"], roi["width"]):
                            raise ValueError("capture dimensions do not match camera calibration ROI")
                    capture_ns = time.perf_counter_ns()
                captured += 1
                if not synthetic and not args.no_world_tag and not world.fixed:
                    wrist = _detect_world_tag(gray, K, dist)
                    if wrist is not None:
                        world.add(*wrist)
                pose = estimator.estimate(gray) if synthetic or args.no_world_tag or world.fixed else None
                faces = len({layout.face_normal[t] for t in pose.tag_ids}) if pose else 0
                solved_faces[faces] = solved_faces.get(faces, 0) + 1
                ok = bool(pose and faces >= args.min_faces and not pose.ambiguous and pose.reproj_px <= 4)
                msg = dict(
                    type="camera",
                    seq=seq,
                    stamp_ns=capture_ns,
                    timestamp_source=timestamp_source,
                    capture_start_ns=grab_start,
                    frame=frame_name,
                    basis="source_z",
                    calibration_id=calibration_id,
                    valid=ok,
                    synthetic=synthetic,
                    tags=pose.num_tags if pose else 0,
                    faces=faces,
                    reproj_px=float(pose.reproj_px) if pose else None,
                )
                msg.update(frame_extra)
                if ok:
                    if synthetic or args.no_world_tag:
                        pos, quat = pose.pos, pose.quat
                    else:
                        rotation, pos = world.to_world(matrix_from_quat(pose.quat), pose.pos)
                        quat = quat_from_matrix(rotation)
                    msg["pose"] = np.concatenate((pos, quat)).tolist()
                    if truth is not None:
                        r_truth, p_truth = truth
                        center_errors.append(float(1000 * np.linalg.norm(pos - p_truth)))
                        axis_dot = float(matrix_from_quat(quat)[:, 2] @ r_truth[:, 2])
                        axis_errors.append(float(np.degrees(np.arccos(np.clip(axis_dot, -1, 1)))))
                        msg.update(center_error_mm=center_errors[-1], axis_error_deg=axis_errors[-1])
                    valid += 1
                    intervals.append((capture_ns - (last_valid or start)) / 1e6)
                    last_valid = capture_ns
                msg["publish_ns"] = time.perf_counter_ns()
                latency.append((msg["publish_ns"] - capture_ns) / 1e6)
                publisher.send_json(msg)
                log.write(json.dumps(msg, allow_nan=False) + "\n")
                messages += 1
            end = time.perf_counter_ns()
            intervals.append((end - (last_valid or start)) / 1e6)
            from .__main__ import stats

            summary = dict(
                frames=captured,
                messages=messages,
                valid=valid,
                valid_ratio=valid / max(captured, 1),
                longest_valid_gap_ms=max(intervals) if intervals else 0,
                capture_return_to_publish_ms=stats(latency),
                solved_face_counts=solved_faces,
                synthetic_center_error_mm=stats(center_errors),
                synthetic_axis_error_deg=stats(axis_errors),
                synthetic_axis_flips=sum(v > 90 for v in axis_errors),
                frame=frame_name,
                timestamp_source=timestamp_source,
                stalled=stalled,
            )
            if rs_capture is not None:
                summary["realsense"] = rs_capture.summary()
            print(json.dumps(summary, indent=2))
        return 0 if not (rs_capture is not None and stalled) else 1
    finally:
        publisher.close(linger=0)
        if rs_capture is not None:
            rs_capture.close()
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    raise SystemExit(main())
