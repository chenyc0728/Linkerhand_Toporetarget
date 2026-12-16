"""Batch full-clip evaluation driver for released Wuji Hand2 pen-spin policies.

Uses ``reports/wuji_hand2_zero_residual_audit.py --full-clip`` (official play
configuration, hold 1.0 s).  Each selected group is evaluated with its matching
released checkpoint policy (or zero raw actions when ``--zero-residual``).
Never overwrites existing per-clip results unless ``--force`` is set.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "reports" / "wuji_hand2_zero_residual_audit.py"
WUJI_ASSETS = Path("/home/chenyc/codes/wuji-mjlab/wuji-mjlab-v2026.10.22-assets/pen_spin")
WUJI_CLIPS = WUJI_ASSETS / "data/rawdata/clips"
WUJI_CHECKPOINTS = WUJI_ASSETS / "checkpoints"
OUT_DIR = ROOT / "output/p5_l20_clip/eval_hand2_full"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["05_multi_axis_two_rotations"],
    )
    parser.add_argument("--clips", nargs="+", default=None)
    parser.add_argument("--zero-residual", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clip_ids = (
        args.clips
        if args.clips is not None
        else [
            f"{group}/{path.stem}"
            for group in args.groups
            for path in sorted((WUJI_CLIPS / group).glob("clip_*.npz"))
        ]
    )
    jobs = []
    for clip_id in clip_ids:
        group = clip_id.split("/", 1)[0]
        clip = clip_id.split("/", 1)[1]
        out_path = args.out_dir / f"{args.label}__{group}__{clip}.json"
        log_path = out_path.with_suffix(".log")
        if out_path.exists() and not args.force:
            jobs.append((clip_id, out_path, None))
            continue
        cmd = [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--full-clip",
            "--clip-id", clip_id,
            "--clips-root", str(WUJI_CLIPS),
            "--output", str(out_path),
        ]
        if not args.zero_residual:
            cmd += [
                "--policy-onnx",
                str(WUJI_CHECKPOINTS / group / "policy.onnx"),
            ]
        jobs.append((clip_id, out_path, (log_path, cmd)))

    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("XDG_CACHE_HOME", str(ROOT / "output/p5_l20_clip/cache"))
    env.setdefault("TMPDIR", str(ROOT / "output/p5_l20_clip"))

    def run(job):
        clip_id, out_path, payload = job
        if payload is None:
            return clip_id, "skipped", 0
        log_path, cmd = payload
        with log_path.open("w") as log:
            result = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        return clip_id, ("ok" if result.returncode == 0 else f"failed:{result.returncode}"), result.returncode

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for clip_id, status, code in pool.map(run, jobs):
            print(f"[{status}] {clip_id}", flush=True)
            if status.startswith("failed"):
                failures.append((clip_id, code))

    summaries = []
    for clip_id in clip_ids:
        group = clip_id.split("/", 1)[0]
        clip = clip_id.split("/", 1)[1]
        out_path = args.out_dir / f"{args.label}__{group}__{clip}.json"
        if not out_path.exists():
            continue
        summary = json.loads(out_path.read_text())["summary"]
        summaries.append({
            "group": group,
            "clip": clip,
            "clip_id": clip_id,
            "trajectory_length": summary.get("trajectory_length"),
            "steps_run": summary["steps_run"],
            "last_applied_frame": summary["last_applied_frame"],
            "stop_reason": summary.get("stop_reason"),
            "max_mm": summary["max_pen_error_to_applied_ref_m"] * 1000.0,
            "p95_mm": summary["p95_pen_error_to_applied_ref_m"] * 1000.0,
            "mean_mm": summary["mean_pen_error_to_applied_ref_m"] * 1000.0,
            "median_mm": summary["median_pen_error_to_applied_ref_m"] * 1000.0,
            "final_mm": summary["final_pen_error_to_applied_ref_m"] * 1000.0,
            "error_mm_at_step": summary["pen_error_mm_at_step"],
            "min_gap_mm": None
            if summary["min_hand_pen_gap_m"] is None
            else summary["min_hand_pen_gap_m"] * 1000.0,
            "frames_with_contact": summary["frames_with_hand_pen_contact"],
            "contact_segment_frame_counts": summary.get("contact_segment_frame_counts", {}),
            "max_raw_action_abs": summary["max_raw_action_abs"],
            "max_processed_action_abs": summary["max_processed_action_abs"],
            "mean_processed_action_abs": summary["mean_processed_action_abs"],
            "processed_saturation_share": summary.get("processed_saturation_share"),
            "processed_near_clip_share": summary.get("processed_near_clip_share"),
            "result_file": str(out_path),
            "config": summary["config"],
        })

    aggregation = {}
    for group in sorted({entry["group"] for entry in summaries}):
        entries = [entry for entry in summaries if entry["group"] == group]
        lengths = [entry["trajectory_length"] for entry in entries if entry["trajectory_length"]]
        total_frames = sum(lengths) if lengths else sum(entry["steps_run"] for entry in entries)
        total_contact = sum(entry["frames_with_contact"] for entry in entries)
        aggregation[group] = {
            "clip_count": len(entries),
            "mean_clip_max_mm": sum(e["max_mm"] for e in entries) / len(entries),
            "median_clip_max_mm": sorted(e["max_mm"] for e in entries)[len(entries) // 2],
            "max_clip_max_mm": max(e["max_mm"] for e in entries),
            "mean_clip_p95_mm": sum(e["p95_mm"] for e in entries) / len(entries),
            "mean_clip_mean_mm": sum(e["mean_mm"] for e in entries) / len(entries),
            "mean_clip_median_mm": sum(e["median_mm"] for e in entries) / len(entries),
            "min_gap_mm": min(
                (e["min_gap_mm"] for e in entries if e["min_gap_mm"] is not None),
                default=None,
            ),
            "contact_frames_total": total_contact,
            "frames_total": sum(e["steps_run"] for e in entries),
            "contact_share": total_contact / max(1, sum(e["steps_run"] for e in entries)),
            "mean_saturated_share": sum(
                e["processed_saturation_share"] for e in entries
                if e["processed_saturation_share"] is not None
            ) / max(1, len(entries)),
            "mean_near_clip_share": sum(
                e["processed_near_clip_share"] for e in entries
                if e["processed_near_clip_share"] is not None
            ) / max(1, len(entries)),
            "clips_below_10mm_max": sum(1 for e in entries if e["max_mm"] <= 10.0),
            "clips_below_50mm_max": sum(1 for e in entries if e["max_mm"] <= 50.0),
            "clips_p95_below_10mm": sum(1 for e in entries if e["p95_mm"] <= 10.0),
        }
    result = {
        "label": args.label,
        "zero_residual": args.zero_residual,
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "failures": failures,
        "groups": aggregation,
        "clips": summaries,
    }
    summary_path = args.out_dir / f"{args.label}.summary.json"
    summary_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nsummary: {summary_path}")
    print(f"{'group':30s} {'n':>2s} {'meanMax':>8s} {'meanP95':>8s} {'meanMean':>8s} {'minGap':>7s} {'contact':>10s} {'sat':>5s} {'<10/<50':>8s}")
    for group, agg in aggregation.items():
        gap = "n/a" if agg["min_gap_mm"] is None else f"{agg['min_gap_mm']:.2f}"
        print(
            f"{group:30s} {agg['clip_count']:2d} {agg['mean_clip_max_mm']:8.2f} "
            f"{agg['mean_clip_p95_mm']:8.2f} {agg['mean_clip_mean_mm']:8.2f} {gap:>7s} "
            f"{agg['contact_frames_total']:5d}/{agg['frames_total']:<4d} "
            f"{agg['mean_saturated_share']:5.2f} "
            f"{agg['clips_below_10mm_max']:2d}/{agg['clips_below_50mm_max']:2d}"
        )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
