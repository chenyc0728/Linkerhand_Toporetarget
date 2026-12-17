"""Recompute enriched full-clip profile metrics from per-clip eval JSONs.

Reads one or more ``*.summary.json`` batch files and the per-clip result files
they reference, then reports (and saves) group aggregates for early/hold/mid/
late windows, failures (>50 mm frames, contact loss), saturation and mimic
residuals.  Works for both L20 and Hand2 full-clip evaluations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def clip_metrics(result_file: str) -> dict:
    payload = json.loads(Path(result_file).read_text())
    summary = payload["summary"]
    frames = payload.get("frames", [])
    errors = np.asarray([f["pen_error_to_applied_ref_m"] for f in frames])
    processed = np.asarray([f["processed_action_max_abs"] for f in frames])
    steps = np.asarray([f["step"] for f in frames])
    applied = np.asarray([f["applied_frame"] for f in frames])
    first150 = errors[steps <= 150]
    hold = errors[steps <= 49]
    over50 = errors > 0.05
    no_contact = [f for f in frames if not f["hand_pen_contacts"]]
    windows = {}
    for name, (lo, hi) in {
        "frames_0_100": (0, 100),
        "frames_101_250": (101, 250),
        "frames_251_500": (251, 500),
        "frames_501_plus": (501, 10**9),
    }.items():
        sel = errors[(applied >= lo) & (applied <= hi)]
        if len(sel):
            windows[name] = {
                "mean_mm": float(sel.mean() * 1000.0),
                "max_mm": float(sel.max() * 1000.0),
                "p95_mm": float(np.percentile(sel, 95) * 1000.0),
            }
    gaps = [c["gap_m"] for f in frames for c in f["hand_pen_contacts"]]
    segment_counts: dict[str, int] = {}
    for f in frames:
        for segment in f["contact_segments"]:
            segment_counts[segment] = segment_counts.get(segment, 0) + 1
    clip_hi = summary.get("config", {}).get("residual_clip")
    hi = None
    if clip_hi is not None:
        hi = max(abs(float(clip_hi[0])), abs(float(clip_hi[1])))
    return {
        "trajectory_length": summary["config"].get("trajectory_length"),
        "steps_run": len(frames),
        "last_applied_frame": int(applied[-1]) if len(applied) else None,
        "stop_reason": summary.get("stop_reason"),
        "max_mm": float(errors.max() * 1000.0),
        "p95_mm": float(np.percentile(errors, 95) * 1000.0),
        "mean_mm": float(errors.mean() * 1000.0),
        "median_mm": float(np.median(errors) * 1000.0),
        "final_mm": float(errors[-1] * 1000.0),
        "first_150_max_mm": float(first150.max() * 1000.0),
        "first_150_p95_mm": float(np.percentile(first150, 95) * 1000.0),
        "first_150_mean_mm": float(first150.mean() * 1000.0),
        "hold_mean_mm": float(hold.mean() * 1000.0),
        "hold_max_mm": float(hold.max() * 1000.0),
        "max_error_applied_frame": int(applied[int(np.argmax(errors))]),
        "first_applied_frame_over_50mm": (int(applied[int(np.argmax(over50))]) if over50.any() else None),
        "frames_over_50mm_count": int(over50.sum()),
        "no_contact_steps": len(no_contact),
        "error_windows": windows,
        "min_gap_mm": float(min(gaps) * 1000.0) if gaps else None,
        "max_processed_action_abs": float(processed.max()),
        "mean_processed_action_abs": float(processed.mean()),
        "processed_saturation_share": (float(np.mean(processed >= hi - 1e-3)) if hi is not None else None),
        "processed_near_clip_share": (float(np.mean(processed >= 0.92 * hi)) if hi is not None else None),
        "max_mimic_residual_rad": max(f.get("mimic_residual_rad", 0.0) for f in frames),
        "contact_segment_frame_counts": segment_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combined = {}
    for summary_path_raw in args.summary:
        summary_path = Path(summary_path_raw)
        batch = json.loads(summary_path.read_text())
        label = batch["label"]
        rows = []
        for entry in batch["clips"]:
            result_file = entry.get("result_file")
            if result_file is None or not Path(result_file).exists():
                continue
            metrics = clip_metrics(result_file)
            metrics.update(
                {
                    "group": entry["group"],
                    "clip": entry["clip"],
                    "clip_id": entry["clip_id"],
                    "result_file": result_file,
                }
            )
            rows.append(metrics)
        groups: dict[str, dict] = {}
        for group in sorted({r["group"] for r in rows}):
            sel = [r for r in rows if r["group"] == group]
            total_steps = sum(r["steps_run"] for r in sel)
            total_contact = sum(r["steps_run"] - r["no_contact_steps"] for r in sel)
            groups[group] = {
                "clip_count": len(sel),
                "mean_clip_max_mm": float(np.mean([r["max_mm"] for r in sel])),
                "mean_clip_p95_mm": float(np.mean([r["p95_mm"] for r in sel])),
                "mean_clip_mean_mm": float(np.mean([r["mean_mm"] for r in sel])),
                "mean_clip_first150_max_mm": float(np.mean([r["first_150_max_mm"] for r in sel])),
                "mean_clip_first150_p95_mm": float(np.mean([r["first_150_p95_mm"] for r in sel])),
                "mean_clip_hold_max_mm": float(np.mean([r["hold_max_mm"] for r in sel])),
                "min_gap_mm": min(
                    (r["min_gap_mm"] for r in sel if r["min_gap_mm"] is not None),
                    default=None,
                ),
                "contact_steps_total": total_contact,
                "steps_total": total_steps,
                "contact_share": total_contact / max(1, total_steps),
                "mean_saturated_share": float(
                    np.mean(
                        [r["processed_saturation_share"] for r in sel if r["processed_saturation_share"] is not None]
                    )
                )
                if any(r["processed_saturation_share"] is not None for r in sel)
                else None,
                "mean_near_clip_share": float(
                    np.mean([r["processed_near_clip_share"] for r in sel if r["processed_near_clip_share"] is not None])
                )
                if any(r["processed_near_clip_share"] is not None for r in sel)
                else None,
                "max_mimic_residual_rad": max(r["max_mimic_residual_rad"] for r in sel),
                "clips_any_over_50mm": sum(1 for r in sel if r["frames_over_50mm_count"] > 0),
                "total_frames_over_50mm": sum(r["frames_over_50mm_count"] for r in sel),
                "clips_max_le_10mm": sum(1 for r in sel if r["max_mm"] <= 10.0),
                "clips_max_le_50mm": sum(1 for r in sel if r["max_mm"] <= 50.0),
            }
        combined[label] = {"summary_path": str(summary_path), "groups": groups, "clips": rows}
        print(f"\n=== {label} ===")
        print(
            f"{'group':30s} {'n':>2s} {'max':>7s} {'p95':>7s} {'mean':>7s} "
            f"{'f150max':>8s} {'f150p95':>8s} {'holdmax':>8s} {'minGap':>7s} "
            f"{'contact':>11s} {'sat':>5s} {'>50clips':>8s} {'<=10/50':>8s}"
        )
        for group, agg in groups.items():
            gap = "n/a" if agg["min_gap_mm"] is None else f"{agg['min_gap_mm']:.2f}"
            sat_str = "n/a" if agg["mean_saturated_share"] is None else f"{agg['mean_saturated_share']:.2f}"
            print(
                f"{group:30s} {agg['clip_count']:2d} {agg['mean_clip_max_mm']:7.2f} "
                f"{agg['mean_clip_p95_mm']:7.2f} {agg['mean_clip_mean_mm']:7.2f} "
                f"{agg['mean_clip_first150_max_mm']:8.2f} "
                f"{agg['mean_clip_first150_p95_mm']:8.2f} "
                f"{agg['mean_clip_hold_max_mm']:8.2f} {gap:>7s} "
                f"{agg['steps_total'] - agg['contact_steps_total']:4d} lost/{agg['steps_total']:<5d} "
                f"{sat_str:>5s} "
                f"{agg['clips_any_over_50mm']:2d}/{agg['clip_count']:<2d}      "
                f"{agg['clips_max_le_10mm']:2d}/{agg['clips_max_le_50mm']:2d}"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(combined, indent=2) + "\n")
    print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
