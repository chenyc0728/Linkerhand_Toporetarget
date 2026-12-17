"""Build a traceable axis-mapping and encoder-microstep identification report.

The report deliberately keeps angle provenance separate: manufacturer nominal
range, user-confirmed endpoint notes, simulation-derived provisional linear
limits, and the actual encoder-code measurements from this campaign. It never
converts the microstep response into a validated real radian curve.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import median

from .axis_map import (
    ACTIVE_AXES,
    AXIS_SPECS,
    GROUP_NAMES,
    load_calibration,
    verify_calibration_slots,
)
from .axis_metrics import load_probe_log

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = ROOT / "l20_sim2real/l20_v11_left_provisional_calibration.json"
DEFAULT_CONTRACT = ROOT / "l20_sim2real/bundle/contract.json"


def _median_or_none(values):
    values = [v for v in values if v is not None]
    return float(median(values)) if values else None


def _strip_metric(m):
    return {k: v for k, v in m.items() if k not in ("spec", "manifest")}


def _concise_test(m):
    coupling = {
        axis: {
            "slot": c["slot"],
            "initial": c["initial"],
            "max_abs_deviation_counts": c["max_abs_deviation_counts"],
            "max_signed_deviation_counts": c["max_signed_deviation_counts"],
            "final_deviation_counts": c["final_deviation_counts"],
        }
        for axis, c in m["coupling"].items()
        if c["max_abs_deviation_counts"] or c["final_deviation_counts"]
    }
    return {
        "log": Path(m.get("log", "")).name,
        "state": m["state"],
        "baseline_code": m["baseline_code"],
        "step_target": m["step_target"],
        "stepped_steady_code": m["stepped_steady_code"],
        "restored_steady_code": m["restored_steady_code"],
        "command_delta_counts": m["command_delta_counts"],
        "observed_delta_counts": m["observed_delta_counts"],
        "response_gain": m["response_gain"],
        "direction": m["direction"],
        "step_ss_error_counts": m["step_ss_error_counts"],
        "restore_ss_error_counts": m["restore_ss_error_counts"],
        "return_offset_counts": m["return_offset_counts"],
        "step": m["step"],
        "restore": m["restore"],
        "max_coupling_counts": m["max_coupling_counts"],
        "coupled_axes": coupling,
        "serial_crosscheck": {
            "max_difference": m["serial_crosscheck"].get("max_difference"),
            "ok": m["serial_crosscheck"].get("ok"),
            "checks": m["serial_crosscheck"].get("checks"),
        },
        "health": m["health"],
        "motion_frames": m["motion_frames"],
        "position_samples": m["position_samples"],
        "baseline_drift_from_first_log_counts": m.get("baseline_drift_from_first_log_counts"),
        "max_abs_baseline_drift_from_first_log_counts": m.get("max_abs_baseline_drift_from_first_log_counts"),
        "target_axis_drift_from_first_log_counts": m.get("target_axis_drift_from_first_log_counts"),
    }


def _aggregate(tests):
    if not tests:
        return None
    return {
        "test_count": len(tests),
        "all_complete": all(t["state"] == "COMPLETE" for t in tests),
        "median_response_gain": _median_or_none([t["response_gain"] for t in tests]),
        "median_observed_delta_counts": _median_or_none([t["observed_delta_counts"] for t in tests]),
        "median_step_ss_error_counts": _median_or_none([t["step_ss_error_counts"] for t in tests]),
        "median_restore_ss_error_counts": _median_or_none([t["restore_ss_error_counts"] for t in tests]),
        "median_return_offset_counts": _median_or_none([t["return_offset_counts"] for t in tests]),
        "median_step_latency_first_change_ms": _median_or_none(
            [t["step"].get("latency_first_change_ms") for t in tests]
        ),
        "median_step_latency_50_ms": _median_or_none([t["step"].get("latency_50_ms") for t in tests]),
        "median_step_latency_90_ms": _median_or_none([t["step"].get("latency_90_ms") for t in tests]),
        "median_step_latency_reach_minus1_ms": _median_or_none(
            [t["step"].get("latency_reach_minus1_ms") for t in tests]
        ),
        "median_step_settle_within_1_ms": _median_or_none([t["step"].get("settle_within_1_ms") for t in tests]),
        "median_restore_latency_first_change_ms": _median_or_none(
            [t["restore"].get("latency_first_change_ms") for t in tests]
        ),
        "median_restore_latency_50_ms": _median_or_none([t["restore"].get("latency_50_ms") for t in tests]),
        "median_restore_latency_reach_minus1_ms": _median_or_none(
            [t["restore"].get("latency_reach_minus1_ms") for t in tests]
        ),
        "median_restore_settle_within_1_ms": _median_or_none([t["restore"].get("settle_within_1_ms") for t in tests]),
        "max_coupling_counts": max((t["max_coupling_counts"] for t in tests), default=0),
        "max_active_temperature_c": max(
            (
                t["health"]["max_active_temperature_c"]
                for t in tests
                if t["health"].get("max_active_temperature_c") is not None
            ),
            default=None,
        ),
    }


def build_report(log_paths, calibration_path=DEFAULT_CALIBRATION, contract_path=DEFAULT_CONTRACT):
    calibration = load_calibration(calibration_path)
    verify_calibration_slots(calibration)
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    contract_active = contract["active_joint_names"]
    if set(contract_active) != set(ACTIVE_AXES):
        raise ValueError("contract active joint names differ from axis mapping")

    measurements = []
    for path in log_paths:
        m = load_probe_log(path)
        m["log"] = str(path)
        measurements.append(m)

    measurements.sort(key=lambda m: m.get("start_stamp_ns") or 0)
    if measurements:
        first_codes = measurements[0]["baseline_codes"]
        for m in measurements:
            drift = {
                axis: m["restore_steady_codes"][AXIS_SPECS[axis]["slot"]] - first_codes[AXIS_SPECS[axis]["slot"]]
                for axis in ACTIVE_AXES
            }
            m["baseline_drift_from_first_log_counts"] = drift
            m["max_abs_baseline_drift_from_first_log_counts"] = max(abs(v) for v in drift.values())
            m["target_axis_drift_from_first_log_counts"] = drift[m["axis"]]

    by_axis = {axis: [] for axis in ACTIVE_AXES}
    for m in measurements:
        by_axis[m["axis"]].append(m)

    axis_mapping = {}
    for axis in ACTIVE_AXES:
        spec = AXIS_SPECS[axis]
        cal = calibration["axes"][axis]
        axis_mapping[axis] = {
            "contract_active_index": contract_active.index(axis),
            "feedback_slot": spec["slot"],
            "feedback_group_command": f"0x{spec['position_group']:02X}",
            "feedback_group_name": GROUP_NAMES[spec["position_group_index"]],
            "feedback_group_index": spec["group_index"],
            "finger": spec["finger"],
            "finger_index": spec["finger_index"],
            "finger_command": f"0x{spec['finger_command']:02X}",
            "serial_byte_index": spec["serial_index"],
            "serial_field": spec["serial_field"],
            "gui_slot": cal.get("gui_slot"),
            "label": cal.get("label"),
            "manufacturer_range_deg": cal.get("manufacturer_range_deg"),
            "provisional_code_rad": {
                "status": calibration.get("status"),
                "codes": cal.get("codes"),
                "radians": cal.get("radians"),
                "confirmed_endpoint": cal.get("confirmed_endpoint"),
                "observed_direction": cal.get("observed_direction"),
            },
            "baseline_window": list(spec["baseline_window"]),
            "target_bounds": list(spec["target_bounds"]),
        }

    provenance_layers = {
        "manufacturer_nominal": {
            "source": "L20_V10_V11 控制协议 V1.0.6 '实际参数和设定参数对应表'",
            "note": (
                "Protocol gives only the full 0..255 angular range per joint; it does not specify code "
                "direction, intermediate curve, hysteresis, or real DIP coupling."
            ),
            "axes": {
                axis: {
                    "protocol_range_deg": calibration["axes"][axis].get("manufacturer_range_deg"),
                    "protocol_group": GROUP_NAMES[AXIS_SPECS[axis]["position_group_index"]],
                    "serial_field": AXIS_SPECS[axis]["serial_field"],
                    "protocol_range_in_sim_axis_naming": True,
                }
                for axis in ACTIVE_AXES
            },
        },
        "user_confirmed": {
            "source": (
                "Existing provisional calibration record from user observations on 2026-12-17; "
                "not re-confirmed for every axis in this run."
            ),
            "axes": {
                axis: {
                    "confirmed_endpoint": calibration["axes"][axis].get("confirmed_endpoint"),
                    "observed_direction": calibration["axes"][axis].get("observed_direction"),
                }
                for axis in ACTIVE_AXES
            },
        },
        "simulation_estimate": {
            "source": (
                "solver XML joint limits carried in l20_v11_left_provisional_calibration.json; "
                "linear interpolation is a provisional estimate only."
            ),
            "passive_dip_model_ratios": {
                "thumb_dip_from_thumb_mcp": 1.1619,
                "index_dip_from_index_pip": 0.8917,
                "middle_dip_from_middle_pip": 0.8917,
                "ring_dip_from_ring_pip": 0.8917,
                "pinky_dip_from_pinky_pip": 0.8917,
            },
            "axes": {
                axis: {
                    "codes": calibration["axes"][axis].get("codes"),
                    "radians": calibration["axes"][axis].get("radians"),
                    "status": "provisional_linear_sim_range",
                }
                for axis in ACTIVE_AXES
            },
        },
        "measured_code_response": {
            "source": "sdk_axis_probe JSONL logs from this campaign.",
            "note": (
                "All measured numbers below are encoder codes and host-monotonic timings. "
                "No real joint angle/radian measurement was made."
            ),
            "axes": {axis: _aggregate([_concise_test(t) for t in by_axis[axis]]) for axis in ACTIVE_AXES},
        },
    }

    code_rad_calibration = {
        "calibration_id": calibration.get("calibration_id"),
        "status": calibration.get("status"),
        "source": calibration.get("source"),
        "usable_by_feedback_JointCalibration": True,
        "actual_angles_measured": False,
        "note": (
            "This section carries the existing provisional code/radian endpoints and makes "
            "each endpoint's provenance explicit. Intermediate values are linear interpolation "
            "in code space, not a measured real-angle curve."
        ),
        "axes": {},
    }
    for axis in ACTIVE_AXES:
        spec = AXIS_SPECS[axis]
        cal = calibration["axes"][axis]
        codes = list(cal.get("codes") or [])
        radians = list(cal.get("radians") or [])
        confirmed = cal.get("confirmed_endpoint")
        confirmed_code = None
        if confirmed:
            token = str(confirmed).strip().split()
            if token and token[0].lstrip("-").isdigit():
                confirmed_code = int(token[0])
        endpoint_provenance = []
        for code, radian in zip(codes, radians, strict=False):
            if confirmed_code is not None and code == confirmed_code:
                source = "user_confirmed_endpoint"
            elif confirmed_code is not None:
                source = "provisional_estimate_opposite_endpoint_linear"
            else:
                source = "provisional_estimate_assumed_direction_linear_from_simulation_limit"
            endpoint_provenance.append(dict(code=code, radian=radian, source=source))
        measured = _aggregate([_concise_test(t) for t in by_axis[axis]]) if by_axis[axis] else None
        code_rad_calibration["axes"][axis] = {
            "slot": spec["slot"],
            "gui_slot": cal.get("gui_slot"),
            "label": cal.get("label"),
            "codes": codes,
            "radians": radians,
            "manufacturer_range_deg": cal.get("manufacturer_range_deg"),
            "confirmed_endpoint": confirmed,
            "observed_direction": cal.get("observed_direction"),
            "endpoint_provenance": endpoint_provenance,
            "measured_code_response_summary": measured,
        }

    measured_axes = [axis for axis in ACTIVE_AXES if by_axis[axis]]
    warm = [
        t["health"].get("max_active_temperature_c")
        for t in measurements
        if t["health"].get("max_active_temperature_c") is not None
    ]
    report = {
        "schema": "l20_axis_identification_report:1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "calibration_id": calibration.get("calibration_id"),
        "calibration_status": calibration.get("status"),
        "measured_axes": measured_axes,
        "untested_axes": [axis for axis in ACTIVE_AXES if axis not in measured_axes],
        "test_count": len(measurements),
        "all_tests_complete": all(m["state"] == "COMPLETE" for m in measurements),
        "any_active_fault": any(m["health"]["active_fault_nonzero"] for m in measurements),
        "temperature_range_c": {
            "min": min(warm) if warm else None,
            "max": max(warm) if warm else None,
        },
        "actual_angles_measured": False,
        "code_rad_curve_status": "provisional_linear_sim_range_not_validated",
        "axis_mapping": axis_mapping,
        "code_rad_calibration": code_rad_calibration,
        "provenance_layers": provenance_layers,
        "measurements": {
            axis: {
                "summary": _aggregate(by_axis[axis]),
                "tests": [_concise_test(t) for t in by_axis[axis]],
            }
            for axis in ACTIVE_AXES
        },
        "timeline": [
            {
                "log": Path(m["log"]).name,
                "axis": m["axis"],
                "start_stamp_ns": m.get("start_stamp_ns"),
                "state": m["state"],
                "max_abs_baseline_drift_from_first_log_counts": m.get("max_abs_baseline_drift_from_first_log_counts"),
                "target_axis_drift_from_first_log_counts": m.get("target_axis_drift_from_first_log_counts"),
                "baseline_drift_from_first_log_counts": m.get("baseline_drift_from_first_log_counts"),
            }
            for m in measurements
        ],
        "limitations": [
            "Encoder code feedback only; no actual joint angle/radian curve was measured.",
            "Single small step down and return per axis; return offset is a single-cycle "
            "hysteresis/deadband proxy, not a full bidirectional calibration.",
            "Latency resolution is bounded by the feedback sampling period; target position "
            "group is queried first in each cycle.",
            "Coupling is observed as feedback deviation on other active slots; mechanical linkage "
            "and passive DIP angles are not independently resolved.",
            "User-confirmed endpoints beyond index_pip were carried from the existing provisional "
            "calibration and were not re-confirmed with external angle measurement in this run.",
        ],
    }
    return report


def _fmt(value, digits=1):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report):
    lines = []
    lines.append("# L20 V11 左手逐轴小幅辨识报告（编码器码位级）")
    lines.append("")
    lines.append(f"- 生成时间：{report['generated_at']}")
    lines.append(f"- 标定 ID / 状态：`{report['calibration_id']}` / `{report['calibration_status']}`")
    lines.append(f"- 已测轴数：{len(report['measured_axes'])}/16；测试次数：{report['test_count']}")
    lines.append(f"- 全部测试 COMPLETE：{report['all_tests_complete']}；存在活动故障：{report['any_active_fault']}")
    tr = report["temperature_range_c"]
    lines.append(f"- 活动关节最高温度范围：{_fmt(tr['min'])}–{_fmt(tr['max'])} °C")
    lines.append(
        "- 实测真实角度：**否**。当前 code↔rad 曲线仍为 `provisional_linear_sim_range`，"
        "不能用本次编码器响应替代真实角度标定。"
    )
    lines.append("")
    lines.append("## 1. 关节映射与命令字段")
    lines.append("")
    lines.append(
        "| 轴 (contract) | 标签 | 契约索引 | 反馈 slot | 反馈组 | 串口命令 | 串口字节 | 厂家范围° | "
        "现有 code→rad（provisional） | 用户确认端点 |"
    )
    lines.append("|---|---|---:|---:|---|---|---|---:|---|---|")
    for axis in ACTIVE_AXES:
        m = report["axis_mapping"][axis]
        cal = m["provisional_code_rad"]
        endpoint = cal.get("confirmed_endpoint") or "未确认"
        if cal.get("observed_direction"):
            endpoint += "；" + cal["observed_direction"]
        lines.append(
            f"| `{axis}` | {m['label']} | {m['contract_active_index']} | {m['feedback_slot']} | "
            f"{m['feedback_group_command']} {m['feedback_group_name']} | {m['finger_command']} ({m['finger']}) | "
            f"{m['serial_byte_index']} ({m['serial_field']}) | {_fmt(m['manufacturer_range_deg'])} | "
            f"{cal['codes'][0]}..{cal['codes'][1]} → {cal['radians'][0]}..{cal['radians'][1]} rad | "
            f"{endpoint} |"
        )
    lines.append("")
    lines.append(
        "说明：现有 provisional 标定中 `thumb_cmc_yaw` 对应协议 ROLL 组 `0x01`（串口字节 1），"
        "`thumb_cmc_roll` 对应协议 YAW 组 `0x02`（串口字节 0）；四指 `*_mcp_roll` 对应协议 "
        "YAW 组 `0x02`（串口字节 0）。本次工具完全沿用现有 slot 映射并逐次核对串口/并联反馈一致，"
        "不新增未经核验的轴对应。"
    )
    lines.append("")
    lines.append("## 2. 实测编码器响应")
    lines.append("")
    lines.append(
        "| 轴 | 次数 | 命令 Δ | 实测 Δ | 方向 | 稳态误差 step/restore (counts) | 回程偏移 (counts) | "
        "首次变化 ms | 50% ms | 90% ms | 到达-1 ms | 稳定±1 ms | 最大耦合 | 最高温°C | 状态 |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for axis in REPORT_AXES_ORDER(report):
        entry = report["measurements"].get(axis)
        if not entry or not entry["tests"]:
            continue
        s = entry["summary"]
        t = entry["tests"][-1]
        lines.append(
            f"| `{axis}` | {s['test_count']} | {t['command_delta_counts']} | {t['observed_delta_counts']} | "
            f"{t['direction']} | {_fmt(t['step_ss_error_counts'])} / {_fmt(t['restore_ss_error_counts'])} | "
            f"{_fmt(t['return_offset_counts'])} | {_fmt(t['step'].get('latency_first_change_ms'))} | "
            f"{_fmt(t['step'].get('latency_50_ms'))} | {_fmt(t['step'].get('latency_90_ms'))} | "
            f"{_fmt(t['step'].get('latency_reach_minus1_ms'))} | {_fmt(t['step'].get('settle_within_1_ms'))} | "
            f"{t['max_coupling_counts']} | {_fmt(t['health'].get('max_active_temperature_c'))} | {t['state']} |"
        )
    lines.append("")
    lines.append("回程恢复延迟与耦合明细（每个已测轴）：")
    lines.append("")
    lines.append(
        "| 轴 | restore 首次变化 ms | restore 50% ms | restore 到达-1 ms | restore 稳定±1 ms | "
        "耦合到的活动轴及最大/最终偏差 (counts) |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for axis in REPORT_AXES_ORDER(report):
        entry = report["measurements"].get(axis)
        if not entry or not entry["tests"]:
            continue
        t = entry["tests"][-1]
        coupled = (
            ", ".join(
                f"`{a}` max {c['max_signed_deviation_counts']:+d}, final {c['final_deviation_counts']:+d}"
                for a, c in t["coupled_axes"].items()
            )
            or "无"
        )
        lines.append(
            f"| `{axis}` | {_fmt(t['restore'].get('latency_first_change_ms'))} | "
            f"{_fmt(t['restore'].get('latency_50_ms'))} | "
            f"{_fmt(t['restore'].get('latency_reach_minus1_ms'))} | "
            f"{_fmt(t['restore'].get('settle_within_1_ms'))} | {coupled} |"
        )
    lines.append("")
    lines.append("## 3. 指标定义与限制")
    lines.append("")
    lines.append(
        "- **码值方向**：命令 Δ 与稳态反馈 Δ 同号记为 `consistent`，反号记为 `opposite`。"
        "物理屈曲方向只在 `index_pip` 有现场用户确认“减码向掌心弯曲”；"
        "其余轴的真实物理方向仍需角度/目视确认。"
    )
    lines.append(
        "- **响应延迟**：以目标位置反馈组 `receive_ns - target.sent_ns` 计算，分辨率受 20 ms "
        "采样周期限制；每次周期先查询目标反馈组以减小固定查询顺序偏差。"
    )
    lines.append("- **稳态误差**：取每阶段最后 200 ms（至少 3 个采样）码值中位数与下发目标的差。")
    lines.append(
        "- **回程偏移**：恢复到初始码后稳态反馈相对初始码的差；单次往返，是本实验中的"
        "回差/死区/漂移代理，不是完整双向回差标定。"
    )
    lines.append(
        "- **耦合**：其他 15 个主动槽相对首次基线的最大绝对反馈变化及恢复后最终偏差。保留 slot 未纳入主动轴统计。"
    )
    lines.append(
        "- 所有运动均为单轴 1–12 counts 小幅往返；每次写入只改变一个串口字段，"
        "其他 5 字段保持基线读回值。异常即锁定且不再写入。"
    )
    lines.append("")
    lines.append("健康与安全记录：")
    lines.append("")
    lines.append("- 活动故障位是否全为 0：" + ("是" if not report["any_active_fault"] else "否"))
    worst_coupling = 0
    for entry in report["measurements"].values():
        if entry["tests"]:
            worst_coupling = max(worst_coupling, max(t["max_coupling_counts"] for t in entry["tests"]))
    lines.append(f"- 全实验最大单轴耦合变化：{worst_coupling} counts")
    lines.append("- 每轴最高活动关节温度已在上表列出；温度上限为实验软件门限（默认 65 °C），不是厂家额定值。")
    lines.append("")
    if len(report["timeline"]) > 1:
        lines.append("## 4. 跨测试基线漂移检查")
        lines.append("")
        lines.append("按主机 monotonic 时间顺序比较每次测试恢复稳态与最早日志首次基线（主动槽最大绝对差）：")
        lines.append("")
        lines.append("| 日志 | 轴 | 目标轴漂移 counts | 全部主动槽最大漂移 counts | 状态 |")
        lines.append("|---|---|---:|---:|---|")
        for item in report["timeline"]:
            lines.append(
                f"| {item['log']} | `{item['axis']}` | "
                f"{_fmt(item['target_axis_drift_from_first_log_counts'])} | "
                f"{_fmt(item['max_abs_baseline_drift_from_first_log_counts'])} | {item['state']} |"
            )
        last_drift = report["timeline"][-1].get("baseline_drift_from_first_log_counts") or {}
        nonzero = {axis: value for axis, value in last_drift.items() if value}
        if nonzero:
            lines.append("")
            lines.append(
                "- 最后一次测试结束时相对首次日志基线的累计码位漂移："
                + "，".join(f"`{axis}` {value:+d}" for axis, value in nonzero.items())
                + "。单次测试内其他轴常出现 −1 count 的耦合残余；同一手指连续测试会逐次累计，"
                "因此后续测试前必须重新评估基线或归零，不能重复累计微步偏差。"
            )
        lines.append("")
    lines.append("## 5. 真实角度验证入口")
    lines.append("")
    lines.append(
        "当前 D415 外参未标定、深度流未验收，且尚无独立测角标定；下一阶段真实 code↔rad 标定见 "
        "`l20_sim2real/angle_measurement_plan.md`。只有完成外部角度同步测量并覆盖实际工作范围后，"
        "才应将标定状态从 provisional 升级，且需同时验证被动 DIP 关系。"
    )
    lines.append("")
    lines.append("## 6. 结论")
    lines.append("")
    lines.append(
        f"- 已完成 {len(report['measured_axes'])} 个主动轴的编码器级小幅往返辨识；"
        f"未测轴：{', '.join(report['untested_axes']) or '无'}。"
    )
    lines.append("- 本次输出仅证明码位响应方向、时序、稳态、回程偏移和反馈耦合，不提供真实弧度曲线。")
    lines.append("- 现有 provisional 映射保持不变；未把模型线性插值或编码器命令当作真实角度。")
    lines.append("")
    return "\n".join(lines)


def REPORT_AXES_ORDER(report):
    return ACTIVE_AXES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", nargs="+", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    ap.add_argument("--out-json", type=Path, default=ROOT / "l20_sim2real/l20_v11_left_axis_identification.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "reports/l20_axis_identification_report.md")
    args = ap.parse_args()
    report = build_report(args.logs, args.calibration, args.contract)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            dict(
                out_json=str(args.out_json),
                out_md=str(args.out_md),
                measured_axes=report["measured_axes"],
                test_count=report["test_count"],
                all_tests_complete=report["all_tests_complete"],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
