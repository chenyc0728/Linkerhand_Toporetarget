"""Intel RealSense D415 capture adapter and profile/timing helpers.

The module deliberately keeps depth and color on the same ``rs.pipeline`` so
that one frameset supplies both streams when requested.  ``stamp_ns`` exposed
to the observer is always the host ``perf_counter_ns`` value measured when the
frameset returns from the RealSense SDK.  Device/hardware timestamps, frame
numbers, frame metadata and their timestamp domains are recorded separately;
they are not silently treated as host monotonic time.
"""
from __future__ import annotations

import importlib.metadata
import time

import cv2
import numpy as np

SUPPORTED_COLOR_FORMATS = ("bgr8", "rgb8")
SUPPORTED_DEPTH_FORMATS = ("z16",)

DEFAULT_COLOR_PREFERENCE = (
    (1280, 720, 30),
    (1280, 720, 60),
    (1280, 720, 15),
    (640, 480, 30),
    (640, 480, 60),
    (848, 480, 30),
    (848, 480, 60),
    (424, 240, 60),
    (1920, 1080, 30),
)
DEFAULT_DEPTH_PREFERENCE = (
    (1280, 720, 30),
    (1280, 720, 15),
    (640, 480, 30),
    (640, 480, 60),
    (848, 480, 30),
    (848, 480, 60),
    (480, 270, 60),
)
# When both streams are auto-selected, keep resolution/frame rate matched.
# On a USB 2.x link start with a conservative pair; the caller can still
# request a specific profile explicitly.
DEFAULT_PAIR_PREFERENCE_USB3 = (
    (1280, 720, 30),
    (640, 480, 30),
    (640, 480, 15),
    (1280, 720, 6),
)
DEFAULT_PAIR_PREFERENCE_USB2 = (
    (640, 480, 15),
    (640, 480, 6),
    (1280, 720, 6),
    (640, 480, 30),
)

# Metadata keys that are useful for latency/timing diagnostics.  Only keys
# reported as supported by the returned frame are read.
METADATA_KEYS = (
    "frame_timestamp",
    "sensor_timestamp",
    "backend_timestamp",
    "time_of_arrival",
    "frame_counter",
    "sequence_id",
    "actual_exposure",
    "actual_fps",
    "gain_level",
    "auto_exposure",
    "exposure_priority",
    "frame_led_power",
    "frame_laser_power",
    "temperature",
)

SENSOR_OPTION_KEYS = (
    "exposure",
    "gain",
    "enable_auto_exposure",
    "auto_exposure_priority",
    "auto_exposure_limit",
    "auto_gain_limit",
    "white_balance",
    "enable_auto_white_balance",
    "global_time_enabled",
    "inter_cam_sync_mode",
    "frames_queue_size",
    "host_performance",
    "depth_units",
    "emitter_enabled",
    "laser_power",
    "visual_preset",
)

DEVICE_INFO_KEYS = (
    "name",
    "serial_number",
    "physical_port",
    "usb_type_descriptor",
    "product_id",
    "product_line",
    "connection_type",
    "firmware_version",
    "recommended_firmware_version",
    "asic_serial_number",
)


class RealSenseUnavailable(RuntimeError):
    """No RealSense SDK or no enumerated device is available."""


class RealSenseError(RuntimeError):
    """A RealSense profile or stream operation failed."""


def import_rs():
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RealSenseUnavailable(
            "pyrealsense2 is unavailable; run with output/realsense_env/Scripts/python.exe"
        ) from exc
    return rs


def rs_version():
    try:
        return importlib.metadata.version("pyrealsense2")
    except importlib.metadata.PackageNotFoundError:
        return None


def enum_name(value):
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name.lower()
    return str(value).rsplit(".", 1)[-1].lower()


def parse_stream_spec(spec):
    """Parse ``WxH@FPS`` or ``WxH`` into a dictionary."""
    if spec is None:
        return None
    text = str(spec).strip().lower()
    if not text:
        raise ValueError("empty stream specification")
    if "@" in text:
        wh, fps_text = text.split("@", 1)
        try:
            fps = int(fps_text)
        except ValueError as exc:
            raise ValueError(f"invalid frame rate in {spec!r}") from exc
    else:
        wh, fps = text, None
    if "x" not in wh:
        raise ValueError(f"stream specification must look like 1280x720@30: {spec!r}")
    try:
        width, height = (int(v) for v in wh.split("x", 1))
    except ValueError as exc:
        raise ValueError(f"invalid resolution in {spec!r}") from exc
    if width <= 0 or height <= 0 or (fps is not None and fps <= 0):
        raise ValueError(f"stream specification values must be positive: {spec!r}")
    return {"width": width, "height": height, "fps": fps}


def _safe_info(device, key):
    rs = import_rs()
    try:
        value = device.get_info(getattr(rs.camera_info, key))
        return str(value) if value is not None else None
    except Exception:
        return None


def device_info(device):
    return {key: _safe_info(device, key) for key in DEVICE_INFO_KEYS}


def sensor_name(sensor, index):
    try:
        rs = import_rs()
        return str(sensor.get_info(rs.camera_info.name))
    except Exception:
        return f"sensor{index}"


def sensor_profiles(sensor):
    """Return ``[(public_record, video_profile), ...]`` for color/depth."""
    rs = import_rs()
    records = []
    for profile in sensor.get_stream_profiles():
        stream = profile.stream_type()
        if stream == rs.stream.color:
            stream_name = "color"
        elif stream == rs.stream.depth:
            stream_name = "depth"
        else:
            continue
        try:
            video = profile.as_video_stream_profile()
            record = {
                "stream": stream_name,
                "width": int(video.width()),
                "height": int(video.height()),
                "fps": int(round(profile.fps())),
                "format": enum_name(profile.format()),
            }
        except Exception:
            continue
        records.append((record, video))
    return records


def read_sensor_options(sensor):
    rs = import_rs()
    options = {}
    for key in SENSOR_OPTION_KEYS:
        opt = getattr(rs.option, key, None)
        if opt is None:
            continue
        try:
            if not sensor.supports(opt):
                continue
            value = float(sensor.get_option(opt))
            entry = {"value": value}
            try:
                description = sensor.get_option_value_description(opt, value)
                if description is not None:
                    entry["description"] = str(description)
            except Exception:
                pass
            options[key] = entry
        except Exception:
            continue
    return options


def intrinsics_report(video_profile):
    intr = video_profile.get_intrinsics()
    coeffs = [float(c) for c in intr.coeffs]
    model = enum_name(intr.model)
    dist, compatible, note = opencv_distortion(model, coeffs)
    return {
        "width": int(intr.width),
        "height": int(intr.height),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.ppx),
        "cy": float(intr.ppy),
        "model": model,
        "coeffs": coeffs,
        "opencv_distortion_compatible": compatible,
        "opencv_dist_coeffs": dist,
        "opencv_note": note,
    }


def opencv_distortion(model, coeffs):
    """Map a librealsense distortion model to OpenCV's 5-parameter model.

    OpenCV's ``projectPoints`` uses the forward Brown-Conrady formula with
    ``[k1, k2, p1, p2, k3]``.  When all RealSense coefficients are zero the
    models are numerically identical (a pinhole) even if the enum name says
    inverse Brown-Conrady.  A non-zero inverse-Brown-Conrady model is not
    silently passed to OpenCV; it needs an explicit rectification step.
    """
    coeffs = [float(c) for c in coeffs]
    zero = all(abs(c) <= 1e-12 for c in coeffs)
    if model == "none" or zero:
        return [0.0, 0.0, 0.0, 0.0, 0.0], True, None
    if model in ("modified_brown_conrady", "brown_conrady") and len(coeffs) >= 5:
        return coeffs[:5], True, None
    if model == "inverse_brown_conrady":
        return None, False, (
            "non-zero inverse_brown_conrady coefficients require image "
            "rectification before OpenCV PnP; raw coefficients are retained"
        )
    return None, False, f"unsupported distortion model for OpenCV: {model}"


def extrinsics_report(from_profile, to_profile):
    ext = from_profile.get_extrinsics_to(to_profile)
    rotation = [float(v) for v in ext.rotation]
    translation = [float(v) for v in ext.translation]
    return {
        "from_stream": "?",
        "to_stream": "?",
        "rotation_row_major": rotation,
        "translation_m": translation,
        "rotation_matrix": [
            rotation[0:3],
            rotation[3:6],
            rotation[6:9],
        ],
        "convention": "p_to = R * p_from + t (librealsense row-major R, metres)",
    }


def _profile_match_score(record, want, stream):
    if record["stream"] != stream:
        return None
    if want is not None:
        if record["width"] != want["width"] or record["height"] != want["height"]:
            return None
        if want["fps"] is not None and record["fps"] != want["fps"]:
            return None
        return 1
    return None


def choose_profile(records, stream, spec=None):
    """Select one profile from ``[(record, video_profile), ...]``.

    ``spec`` is a parsed ``WxH@FPS`` dictionary or None.  Without a spec the
    preference table is used, then the largest resolution/frame-rate profile.
    Only color formats usable for grayscale conversion (bgr8/rgb8) and z16
    depth are considered.
    """
    allowed = SUPPORTED_COLOR_FORMATS if stream == "color" else SUPPORTED_DEPTH_FORMATS
    candidates = [
        (record, profile) for record, profile in records
        if record["stream"] == stream and record["format"] in allowed
    ]
    if not candidates:
        available = sorted({(r["width"], r["height"], r["fps"], r["format"])
                            for r, _ in records if r["stream"] == stream})
        raise RealSenseError(
            f"no supported {stream} profiles (allowed formats {allowed}); available={available}"
        )
    if spec is not None:
        matching = [item for item in candidates
                    if item[0]["width"] == spec["width"]
                    and item[0]["height"] == spec["height"]
                    and (spec["fps"] is None or item[0]["fps"] == spec["fps"])]
        if not matching:
            available = sorted({(r["width"], r["height"], r["fps"], r["format"])
                                for r, _ in candidates})
            raise RealSenseError(
                f"requested {stream} profile {spec} is not supported; available={available}"
            )
    else:
        preference = DEFAULT_COLOR_PREFERENCE if stream == "color" else DEFAULT_DEPTH_PREFERENCE
        matching = []
        for width, height, fps in preference:
            matching = [item for item in candidates
                        if item[0]["width"] == width
                        and item[0]["height"] == height
                        and item[0]["fps"] == fps]
            if matching:
                break
        if not matching:
            matching = sorted(
                candidates,
                key=lambda item: (item[0]["width"] * item[0]["height"],
                                  item[0]["fps"]),
                reverse=True,
            )
    # Prefer an explicit format order if the same profile appears with several
    # pixel formats (for example bgr8 and rgb8).
    preferred_formats = allowed
    matching.sort(key=lambda item: preferred_formats.index(item[0]["format"]))
    record, profile = matching[0]
    return dict(record), profile


def frame_metadata(rs, frame, keys=METADATA_KEYS):
    out = {}
    for key in keys:
        enum = getattr(rs.frame_metadata_value, key, None)
        if enum is None:
            continue
        try:
            if not frame.supports_frame_metadata(enum):
                continue
            value = frame.get_frame_metadata(enum)
            out[key] = int(value) if isinstance(value, int) else float(value)
        except Exception:
            continue
    return out


def frame_timing(rs, frame, metadata_keys=METADATA_KEYS):
    try:
        domain = enum_name(frame.get_frame_timestamp_domain())
    except Exception:
        domain = "unknown"
    try:
        timestamp_ms = float(frame.get_timestamp())
    except Exception:
        timestamp_ms = None
    try:
        frame_number = int(frame.get_frame_number())
    except Exception:
        frame_number = None
    return {
        "frame_number": frame_number,
        "timestamp_ms": timestamp_ms,
        "timestamp_domain": domain,
        "metadata": frame_metadata(rs, frame, metadata_keys),
    }


def color_stats(array):
    arr = np.asarray(array)
    if arr.size == 0:
        return {"empty": True}
    channels = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "mean": [float(v) for v in channels.mean(axis=0)],
        "std": [float(v) for v in channels.std(axis=0)],
        "min": [float(v) for v in channels.min(axis=0)],
        "max": [float(v) for v in channels.max(axis=0)],
        "flat_frame": bool(float(channels.std()) < 1e-9),
    }


def depth_stats(depth_frame, *, detailed=False):
    raw = np.asanyarray(depth_frame.get_data())
    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise RealSenseError(f"unexpected depth array shape: {arr.shape}")
    nonzero = arr[arr > 0]
    out = {
        "width": int(depth_frame.get_width()),
        "height": int(depth_frame.get_height()),
        "dtype": str(arr.dtype),
        "pixel_count": int(arr.size),
        "nonzero_pixels": int(nonzero.size),
        "valid_fraction": float(nonzero.size / arr.size) if arr.size else 0.0,
        "raw_min": int(arr.min()) if arr.size else None,
        "raw_max": int(arr.max()) if arr.size else None,
    }
    if detailed and nonzero.size:
        out["nonzero_raw_p1_p50_p99"] = [
            float(v) for v in np.percentile(nonzero, [1, 50, 99])
        ]
    if detailed:
        out["raw_array"] = arr.copy()
    return out


def ms_stats(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    p = np.percentile(arr, [50, 95, 99, 100])
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "mean": float(arr.mean()),
        "p50": float(p[0]),
        "p95": float(p[1]),
        "p99": float(p[2]),
        "max": float(p[3]),
        "last": float(arr[-1]),
    }


def frame_number_gaps(numbers):
    values = [int(v) for v in numbers if v is not None]
    if len(values) < 2:
        return {"count": len(values), "gaps": 0, "missing_frames": 0,
                "non_monotonic": 0, "first": values[0] if values else None,
                "last": values[-1] if values else None}
    diff = np.diff(np.asarray(values, dtype=np.int64))
    gaps = int(np.sum(diff > 1))
    return {
        "count": len(values),
        "first": values[0],
        "last": values[-1],
        "gaps": gaps,
        "missing_frames": int(np.sum(np.maximum(diff - 1, 0))),
        "non_monotonic": int(np.sum(diff <= 0)),
    }


def fit_device_clock(rows, stream):
    """Fit device timestamp ms to host arrival ns and measure jitter.

    The fitted offset includes the unknown device clock origin and the SDK/USB
    delivery pipeline.  Its residual quantifies clock/delivery jitter; it is
    not an absolute exposure-to-host latency measurement.
    """
    pairs = []
    for row in rows:
        info = row.get(stream)
        if not info or info.get("timestamp_ms") is None or row.get("arrival_ns") is None:
            continue
        pairs.append((float(info["timestamp_ms"]) * 1e6, float(row["arrival_ns"])))
    if len(pairs) < 3:
        return {"samples": len(pairs), "available": False}
    x = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if np.ptp(x) <= 0:
        return {"samples": len(pairs), "available": False, "reason": "device timestamp did not advance"}
    # Fit relative to the first sample: epoch-sized timestamps destroy
    # precision if passed directly into a normal-equation/lstsq solve.
    x0, y0 = x[0], y[0]
    dx, dy = x - x0, y - y0
    design = np.column_stack((dx, np.ones_like(dx)))
    slope, intercept = np.linalg.lstsq(design, dy, rcond=None)[0]
    residual_ms = (dy - (slope * dx + intercept)) / 1e6
    median_offset_ms = float(np.median(y - x) / 1e6)
    absolute_intercept_ns = y0 + intercept - slope * x0
    return {
        "samples": len(pairs),
        "available": True,
        "slope_host_ns_per_device_ns": float(slope),
        "device_span_ms": float((x[-1] - x[0]) / 1e6),
        "offset_at_device_zero_s": float(absolute_intercept_ns / 1e9),
        "median_host_minus_device_ms": median_offset_ms,
        "residual_ms": ms_stats(residual_ms),
        "note": "fit offset includes device clock origin and delivery pipeline; "
                "not absolute exposure-to-host latency",
    }


def make_camera_yaml(selected, intrinsics, options):
    """Build the intrinsic camera YAML consumed by the existing observer."""
    coeffs = intrinsics.get("opencv_dist_coeffs")
    if coeffs is None:
        return None
    width = int(selected["width"])
    height = int(selected["height"])
    exposure = options.get("exposure", {}).get("value")
    gain = options.get("gain", {}).get("value")
    return {
        "sensor": {"full_width": width, "full_height": height},
        "roi": {"offset_x": 0, "offset_y": 0, "width": width, "height": height},
        "intrinsics": {
            "fx": float(intrinsics["fx"]),
            "fy": float(intrinsics["fy"]),
            "cx": float(intrinsics["cx"]),
            "cy": float(intrinsics["cy"]),
        },
        "distortion": {
            "k1": float(coeffs[0]),
            "k2": float(coeffs[1]),
            "p1": float(coeffs[2]),
            "p2": float(coeffs[3]),
            "k3": float(coeffs[4]),
        },
        "capture": {
            "exposure_time": None if exposure is None else float(exposure),
            "gain": None if gain is None else float(gain),
            "frame_rate": int(selected["fps"]),
        },
    }


class RealSenseCapture:
    """Own one RealSense pipeline and return timestamped color/depth frames."""

    def __init__(
        self,
        *,
        serial=None,
        color_stream=None,
        depth=False,
        depth_stream=None,
        timeout_ms=5000,
        pixel_stats=False,
        metadata_keys=METADATA_KEYS,
        global_time=None,
    ):
        self.rs = rs = import_rs()
        self.timeout_ms = int(timeout_ms)
        self.pixel_stats = bool(pixel_stats)
        self.metadata_keys = tuple(metadata_keys)
        devices = list(rs.context().query_devices())
        if not devices:
            raise RealSenseUnavailable(
                "no RealSense device enumerated; check USB cable/port and driver"
            )
        if serial is not None:
            matches = [d for d in devices
                       if _safe_info(d, "serial_number") == str(serial)]
            if not matches:
                available = [_safe_info(d, "serial_number") for d in devices]
                raise RealSenseUnavailable(
                    f"RealSense serial {serial!r} not found; available={available}"
                )
            device = matches[0]
        else:
            device = devices[0]
        self.device = device
        self.device_info = device_info(device)
        sensors = list(device.query_sensors())
        self.color_sensor = next((s for s in sensors if s.is_color_sensor()), None)
        self.depth_sensor = next((s for s in sensors if s.is_depth_sensor()), None)
        if self.color_sensor is None:
            raise RealSenseError("RealSense device has no color sensor")
        self.enable_depth = bool(depth)
        if self.enable_depth and self.depth_sensor is None:
            raise RealSenseError("RealSense device has no depth sensor")

        color_records = sensor_profiles(self.color_sensor)
        self.color_prestart_options = read_sensor_options(self.color_sensor)
        color_spec = parse_stream_spec(color_stream)
        depth_spec = parse_stream_spec(depth_stream)
        depth_records = sensor_profiles(self.depth_sensor) if self.enable_depth else []
        if self.enable_depth:
            self.depth_prestart_options = read_sensor_options(self.depth_sensor)
        else:
            self.depth_prestart_options = {}

        self.selected_depth = None
        self.depth_profile = None
        self.depth_intrinsics = None
        pair_selected = False
        if (self.enable_depth and color_spec is None and depth_spec is None):
            usb = str(self.device_info.get("usb_type_descriptor") or "")
            prefs = (DEFAULT_PAIR_PREFERENCE_USB2 if usb.startswith("2")
                     else DEFAULT_PAIR_PREFERENCE_USB3)
            for width, height, fps in prefs:
                pair_spec = {"width": width, "height": height, "fps": fps}
                try:
                    c_rec, c_prof = choose_profile(color_records, "color", pair_spec)
                    d_rec, d_prof = choose_profile(depth_records, "depth", pair_spec)
                except RealSenseError:
                    continue
                self.selected_color, self.color_profile = c_rec, c_prof
                self.selected_depth, self.depth_profile = d_rec, d_prof
                pair_selected = True
                break
        if not pair_selected:
            self.selected_color, self.color_profile = choose_profile(
                color_records, "color", color_spec
            )
        self.color_intrinsics = intrinsics_report(self.color_profile)

        if self.enable_depth and not pair_selected:
            if depth_spec is None:
                # Pair depth with the selected color resolution/fps when it is
                # offered, then the same resolution, then the depth preference.
                pair_spec = {
                    "width": self.selected_color["width"],
                    "height": self.selected_color["height"],
                    "fps": self.selected_color["fps"],
                }
                try:
                    self.selected_depth, self.depth_profile = choose_profile(
                        depth_records, "depth", pair_spec
                    )
                except RealSenseError:
                    same_resolution = {
                        "width": self.selected_color["width"],
                        "height": self.selected_color["height"],
                        "fps": None,
                    }
                    try:
                        self.selected_depth, self.depth_profile = choose_profile(
                            depth_records, "depth", same_resolution
                        )
                    except RealSenseError:
                        self.selected_depth, self.depth_profile = choose_profile(
                            depth_records, "depth", None
                        )
            else:
                self.selected_depth, self.depth_profile = choose_profile(
                    depth_records, "depth", depth_spec
                )
        if self.enable_depth:
            self.depth_intrinsics = intrinsics_report(self.depth_profile)

        self.extrinsics = {
            "color_to_depth": None,
            "depth_to_color": None,
        }
        if self.depth_profile is not None:
            self.extrinsics["color_to_depth"] = extrinsics_report(
                self.color_profile, self.depth_profile
            )
            self.extrinsics["color_to_depth"]["from_stream"] = "color"
            self.extrinsics["color_to_depth"]["to_stream"] = "depth"
            self.extrinsics["depth_to_color"] = extrinsics_report(
                self.depth_profile, self.color_profile
            )
            self.extrinsics["depth_to_color"]["from_stream"] = "depth"
            self.extrinsics["depth_to_color"]["to_stream"] = "color"

        config = rs.config()
        color_format = getattr(rs.format, self.selected_color["format"])
        config.enable_stream(
            rs.stream.color,
            self.selected_color["width"],
            self.selected_color["height"],
            color_format,
            self.selected_color["fps"],
        )
        if self.enable_depth:
            depth_format = getattr(rs.format, self.selected_depth["format"])
            config.enable_stream(
                rs.stream.depth,
                self.selected_depth["width"],
                self.selected_depth["height"],
                depth_format,
                self.selected_depth["fps"],
            )
        self._option_warnings = []
        if global_time is not None:
            for sensor in (self.color_sensor, self.depth_sensor):
                if sensor is None:
                    continue
                try:
                    opt = rs.option.global_time_enabled
                    if sensor.supports(opt):
                        sensor.set_option(opt, 1.0 if global_time else 0.0)
                except Exception as exc:
                    self._option_warnings.append(repr(exc))

        self.pipeline = rs.pipeline()
        self.pipeline_started = False
        try:
            self.active_profile = self.pipeline.start(config)
            self.pipeline_started = True
        except Exception as exc:
            raise RealSenseError(f"failed to start RealSense pipeline: {exc}") from exc
        self.start_ns = time.perf_counter_ns()
        self.depth_scale = None
        if self.enable_depth:
            try:
                self.depth_scale = float(self.depth_sensor.get_depth_scale())
            except Exception:
                try:
                    self.depth_scale = float(
                        self.depth_sensor.get_option(rs.option.depth_units)
                    )
                except Exception:
                    self.depth_scale = None

        self.active_color_intrinsics = self.color_intrinsics
        self.active_depth_intrinsics = self.depth_intrinsics
        try:
            active_color = self.active_profile.get_stream(rs.stream.color)
            self.active_color_intrinsics = intrinsics_report(
                active_color.as_video_stream_profile()
            )
        except Exception:
            pass
        if self.enable_depth:
            try:
                active_depth = self.active_profile.get_stream(rs.stream.depth)
                self.active_depth_intrinsics = intrinsics_report(
                    active_depth.as_video_stream_profile()
                )
            except Exception:
                pass

        self.color_poststart_options = read_sensor_options(self.color_sensor)
        self.depth_poststart_options = (
            read_sensor_options(self.depth_sensor) if self.enable_depth else {}
        )
        self.timeouts = 0
        self.bad_framesets = 0
        self.read_count = 0
        self.last_error = None
        self._rows = []

    def describe(self):
        return {
            "device_info": self.device_info,
            "color_profile": self.selected_color,
            "depth_profile": self.selected_depth,
            "color_intrinsics": self.color_intrinsics,
            "active_color_intrinsics": self.active_color_intrinsics,
            "depth_intrinsics": self.depth_intrinsics,
            "active_depth_intrinsics": self.active_depth_intrinsics,
            "extrinsics": self.extrinsics,
            "depth_scale_m_per_unit": self.depth_scale,
            "color_sensor_options_prestart": self.color_prestart_options,
            "color_sensor_options_poststart": self.color_poststart_options,
            "depth_sensor_options_prestart": self.depth_prestart_options,
            "depth_sensor_options_poststart": self.depth_poststart_options,
            "option_warnings": list(self._option_warnings),
            "pyrealsense2_version": rs_version(),
            "requested_timeout_ms": self.timeout_ms,
        }

    def read(self, *, keep_arrays=False, timeout_ms=None):
        """Return one frameset or None on timeout/error.

        Arrays are only copied when ``keep_arrays`` is true; callers that save
        frames should request copies explicitly.
        """
        rs = self.rs
        grab_start_ns = time.perf_counter_ns()
        wait_ms = self.timeout_ms if timeout_ms is None else max(1, int(timeout_ms))
        try:
            frames = self.pipeline.wait_for_frames(wait_ms)
        except RuntimeError as exc:
            self.timeouts += 1
            self.last_error = str(exc)
            return None
        arrival_ns = time.perf_counter_ns()
        arrival_wall_ns = time.time_ns()
        color_frame = frames.get_color_frame()
        if not color_frame:
            self.bad_framesets += 1
            self.last_error = "frameset does not contain a color frame"
            return None
        raw_color = np.asanyarray(color_frame.get_data())
        if raw_color.ndim != 3 or raw_color.shape[2] < 3:
            self.bad_framesets += 1
            self.last_error = f"unexpected color array shape {raw_color.shape}"
            return None
        if self.selected_color["format"] == "rgb8":
            bgr = cv2.cvtColor(raw_color, cv2.COLOR_RGB2BGR)
        elif raw_color.shape[2] == 4:
            bgr = np.ascontiguousarray(raw_color[:, :, :3])
        else:
            bgr = np.ascontiguousarray(raw_color)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        color_timing = frame_timing(rs, color_frame, self.metadata_keys)
        depth_timing = None
        depth_stat = None
        depth_raw = None
        depth_frame = frames.get_depth_frame() if self.enable_depth else None
        if self.enable_depth:
            if depth_frame is None:
                self.bad_framesets += 1
                self.last_error = "frameset does not contain a depth frame"
            else:
                depth_timing = frame_timing(rs, depth_frame, self.metadata_keys)
                if self.pixel_stats or keep_arrays:
                    detailed = bool(self.pixel_stats)
                    depth_stat = depth_stats(depth_frame, detailed=detailed)
                    if detailed and "raw_array" in depth_stat:
                        depth_raw = depth_stat.pop("raw_array")
                else:
                    # Even outside diagnostic mode retain a cheap validity
                    # fraction so the observer log records stream health.
                    depth_stat = depth_stats(depth_frame, detailed=False)

        color_stat = color_stats(raw_color) if self.pixel_stats else None
        row = {
            "seq": self.read_count,
            "grab_start_ns": grab_start_ns,
            "arrival_ns": arrival_ns,
            "arrival_wall_ns": arrival_wall_ns,
            "wait_ms": (arrival_ns - grab_start_ns) / 1e6,
            "color": color_timing,
            "depth": depth_timing,
            "color_stats": color_stat,
            "depth_stats": depth_stat,
        }
        self._rows.append(row)
        self.read_count += 1
        result = {
            "gray": gray,
            "bgr": bgr if keep_arrays else None,
            "arrival_ns": arrival_ns,
            "arrival_wall_ns": arrival_wall_ns,
            "grab_start_ns": grab_start_ns,
            "wait_ms": row["wait_ms"],
            "color": color_timing,
            "depth": depth_timing,
            "depth_stats": depth_stat,
            "color_stats": color_stat,
            "seq": row["seq"],
        }
        if depth_raw is not None:
            result["depth_raw"] = depth_raw
        if keep_arrays and depth_frame is not None and "depth_raw" not in result:
            result["depth_raw"] = np.asarray(depth_frame.get_data()).copy()
        return result

    def summary(self, rows=None):
        rows = list(self._rows if rows is None else rows)
        n = len(rows)
        arrivals = [r["arrival_ns"] for r in rows]
        waits = [r["wait_ms"] for r in rows]
        arrival_intervals = [
            (arrivals[i] - arrivals[i - 1]) / 1e6 for i in range(1, n)
        ]
        color_ts = [r["color"]["timestamp_ms"] for r in rows
                    if r.get("color") and r["color"].get("timestamp_ms") is not None]
        color_intervals = [
            color_ts[i] - color_ts[i - 1] for i in range(1, len(color_ts))
        ]
        color_domains = {}
        for r in rows:
            domain = r.get("color", {}).get("timestamp_domain", "unknown")
            color_domains[domain] = color_domains.get(domain, 0) + 1
        depth_present = sum(1 for r in rows if r.get("depth") is not None)
        depth_domains = {}
        depth_ts = []
        skew = []
        for r in rows:
            d = r.get("depth")
            if not d:
                continue
            domain = d.get("timestamp_domain", "unknown")
            depth_domains[domain] = depth_domains.get(domain, 0) + 1
            if d.get("timestamp_ms") is not None:
                depth_ts.append(d["timestamp_ms"])
                c = r.get("color", {}).get("timestamp_ms")
                if c is not None:
                    skew.append(d["timestamp_ms"] - c)
        depth_intervals = [
            depth_ts[i] - depth_ts[i - 1] for i in range(1, len(depth_ts))
        ]
        duration_s = (arrivals[-1] - arrivals[0]) / 1e9 if n > 1 else 0.0
        actual_fps = (n - 1) / duration_s if duration_s > 0 else None
        depth_stats_rows = [r["depth_stats"] for r in rows if r.get("depth_stats")]
        color_stats_rows = [r["color_stats"] for r in rows if r.get("color_stats")]
        exposure = []
        metadata_keys_seen = {}
        wall_minus_system = []
        wall_minus_backend = []
        for r in rows:
            c = r.get("color") or {}
            meta = c.get("metadata", {})
            for key in meta:
                metadata_keys_seen[key] = metadata_keys_seen.get(key, 0) + 1
            if "actual_exposure" in meta:
                exposure.append(float(meta["actual_exposure"]))
            arrival_wall = r.get("arrival_wall_ns")
            if (arrival_wall is not None
                    and c.get("timestamp_domain") == "system_time"
                    and c.get("timestamp_ms") is not None):
                wall_minus_system.append(
                    (arrival_wall - float(c["timestamp_ms"]) * 1e6) / 1e6
                )
            if (arrival_wall is not None
                    and meta.get("backend_timestamp") is not None):
                wall_minus_backend.append(
                    (arrival_wall - float(meta["backend_timestamp"]) * 1e6) / 1e6
                )
        return {
            "device_info": self.device_info,
            "selected_color": self.selected_color,
            "selected_depth": self.selected_depth,
            "depth_scale_m_per_unit": self.depth_scale,
            "requested_timeout_ms": self.timeout_ms,
            "framesets": n,
            "depth_frames": depth_present,
            "timeouts": self.timeouts,
            "bad_framesets": self.bad_framesets,
            "last_error": self.last_error,
            "duration_s": duration_s,
            "actual_fps": actual_fps,
            "requested_color_fps": self.selected_color["fps"],
            "fps_ratio": (actual_fps / self.selected_color["fps"])
            if actual_fps is not None and self.selected_color["fps"] else None,
            "arrival_intervals_ms": ms_stats(arrival_intervals),
            "wait_for_frames_ms": ms_stats(waits),
            "color_device_intervals_ms": ms_stats(color_intervals),
            "depth_device_intervals_ms": ms_stats(depth_intervals),
            "color_timestamp_domains": color_domains,
            "depth_timestamp_domains": depth_domains,
            "depth_minus_color_timestamp_ms": ms_stats(skew),
            "color_frame_numbers": frame_number_gaps(
                [r.get("color", {}).get("frame_number") for r in rows]
            ),
            "depth_frame_numbers": frame_number_gaps(
                [r.get("depth", {}).get("frame_number") if r.get("depth") else None
                 for r in rows]
            ),
            "clock_fit_color": fit_device_clock(rows, "color"),
            "clock_fit_depth": fit_device_clock(rows, "depth"),
            "host_wall_minus_system_timestamp_ms": ms_stats(wall_minus_system),
            "host_wall_minus_backend_timestamp_ms": ms_stats(wall_minus_backend),
            "color_metadata_present_in_frames": metadata_keys_seen,
            "actual_exposure_metadata_stats": ms_stats(exposure),
            "color_stats": {
                "mean": [float(np.mean([s["mean"][i] for s in color_stats_rows]))
                         for i in range(3)]
                if color_stats_rows and color_stats_rows[0].get("mean") else None,
                "mean_std_over_time": [float(np.mean([s["std"][i] for s in color_stats_rows]))
                                       for i in range(3)]
                if color_stats_rows and color_stats_rows[0].get("std") else None,
                "flat_frames": int(sum(1 for s in color_stats_rows if s.get("flat_frame"))),
            },
            "depth_valid_fraction": ms_stats(
                [s["valid_fraction"] for s in depth_stats_rows]
            ),
            "depth_nonzero_pixels": ms_stats(
                [s["nonzero_pixels"] for s in depth_stats_rows]
            ),
        }

    def close(self):
        if getattr(self, "pipeline_started", False):
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline_started = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
