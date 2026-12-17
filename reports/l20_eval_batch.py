"""Batch full-clip evaluation driver for L20 pen-spin policies/ablations.

Runs ``reports/l20_eval_full.py`` in parallel worker processes for each selected
clip, then aggregates the per-clip summaries into one JSON and a printable
table.  Never overwrites an existing per-clip result unless ``--force`` is set.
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
EVAL_SCRIPT = ROOT / "reports" / "l20_eval_full.py"
CLIPS_ROOT = ROOT / "output/p5_l20_clip/clips"
DEFAULT_OUT_DIR = ROOT / "output/p5_l20_clip/eval_full"
GROUPS = (
    "01_single_axis",
    "02_continuous_single_axis",
    "03_continuous_multi_axis",
    "04_stable_grasp_rotation",
    "05_multi_axis_two_rotations",
)


def clips_in_group(group: str) -> list[str]:
    return sorted(f"{group}/{path.stem}" for path in (CLIPS_ROOT / group).glob("clip_*.npz"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-onnx", type=Path, default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--groups", nargs="+", default=["05_multi_axis_two_rotations"])
    parser.add_argument("--clips", nargs="+", default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hold-s", type=float, default=None)
    parser.add_argument("--residual-clip", nargs=2, type=float, default=None)
    parser.add_argument("--no-residual-clip", action="store_true")
    parser.add_argument("--action-scale", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--mimic-solref", type=float, default=None)
    parser.add_argument("--physics-dt", type=float, default=None)
    parser.add_argument("--pen-mass", type=float, default=None)
    parser.add_argument("--kp-scale", type=float, default=None)
    parser.add_argument("--kv-scale", type=float, default=None)
    parser.add_argument("--impratio", type=float, default=None)
    parser.add_argument("--cone", choices=("pyramidal", "elliptic"), default=None)
    parser.add_argument("--hand-mass-scale", type=float, default=None)
    parser.add_argument("--capsule-proxy", action="store_true")
    parser.add_argument("--capsule-skip-metacarpals", action="store_true")
    parser.add_argument("--disable-refsafe", action="store_true")
    parser.add_argument("--zero-gravity", action="store_true")
    parser.add_argument("--training-obs", action="store_true")
    parser.add_argument("--action-mask-prob", type=float, default=0.0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clip_ids = (
        args.clips if args.clips is not None else [clip for group in args.groups for clip in clips_in_group(group)]
    )
    if not clip_ids:
        raise RuntimeError("no clips selected")

    common: list[str] = []
    if args.steps is not None:
        common += ["--steps", str(args.steps)]
    if args.hold_s is not None:
        common += ["--hold-s", str(args.hold_s)]
    if args.residual_clip is not None:
        common += ["--residual-clip", *map(str, args.residual_clip)]
    if args.no_residual_clip:
        common.append("--no-residual-clip")
    for flag, value in (
        ("--action-scale", args.action_scale),
        ("--alpha", args.alpha),
        ("--mimic-solref", args.mimic_solref),
        ("--physics-dt", args.physics_dt),
        ("--pen-mass", args.pen_mass),
        ("--kp-scale", args.kp_scale),
        ("--kv-scale", args.kv_scale),
        ("--impratio", args.impratio),
        ("--cone", args.cone),
        ("--hand-mass-scale", args.hand_mass_scale),
    ):
        if value is not None:
            common += [flag, str(value)]
    if args.capsule_proxy:
        common.append("--capsule-proxy")
    if args.capsule_skip_metacarpals:
        common.append("--capsule-skip-metacarpals")
    if args.disable_refsafe:
        common.append("--disable-refsafe")
    if args.zero_gravity:
        common.append("--zero-gravity")
    if args.training_obs:
        common.append("--training-obs")
        common += ["--action-mask-prob", str(args.action_mask_prob)]
    if args.summary_only:
        common.append("--summary-only")

    jobs = []
    for clip_id in clip_ids:
        group = clip_id.split("/", 1)[0]
        clip = clip_id.split("/", 1)[1]
        out_path = args.out_dir / f"{args.label}__{group}__{clip}.json"
        log_path = out_path.with_suffix(".log")
        if out_path.exists() and not args.force:
            jobs.append((clip_id, out_path, log_path, None))
            continue
        cmd = [
            sys.executable,
            str(EVAL_SCRIPT),
            "--clip-id",
            clip_id,
            "--clips-root",
            str(CLIPS_ROOT),
            "--output",
            str(out_path),
            "--label",
            args.label,
            *common,
        ]
        if args.policy_onnx is not None:
            cmd += ["--policy-onnx", str(args.policy_onnx)]
        jobs.append((clip_id, out_path, log_path, cmd))

    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("XDG_CACHE_HOME", str(ROOT / "output/p5_l20_clip/cache"))
    env.setdefault("TMPDIR", str(ROOT / "output/p5_l20_clip"))

    def run(job):
        clip_id, out_path, log_path, cmd = job
        if cmd is None:
            return clip_id, "skipped", 0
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
        payload = json.loads(out_path.read_text())
        summary = payload["summary"]
        summaries.append(
            {
                "group": group,
                "clip": clip,
                "clip_id": clip_id,
                "trajectory_length": summary["config"]["trajectory_length"],
                "steps_run": summary["steps_run"],
                "distinct_applied_frames": summary["distinct_applied_frames"],
                "stop_reason": summary["stop_reason"],
                "max_mm": summary["max_pen_error_to_applied_ref_m"] * 1000.0,
                "p95_mm": summary["p95_pen_error_to_applied_ref_m"] * 1000.0,
                "mean_mm": summary["mean_pen_error_to_applied_ref_m"] * 1000.0,
                "median_mm": summary["median_pen_error_to_applied_ref_m"] * 1000.0,
                "final_mm": summary["final_pen_error_to_applied_ref_m"] * 1000.0,
                "error_mm_at_step": summary["pen_error_mm_at_step"],
                "first_150_max_mm": summary.get("first_150_max_mm"),
                "first_150_p95_mm": summary.get("first_150_p95_mm"),
                "first_150_mean_mm": summary.get("first_150_mean_mm"),
                "hold_mean_mm": summary.get("hold_mean_mm"),
                "hold_max_mm": summary.get("hold_max_mm"),
                "max_error_applied_frame": summary.get("max_error_applied_frame"),
                "first_applied_frame_over_50mm": summary.get("first_applied_frame_over_50mm"),
                "frames_over_50mm_count": summary.get("frames_over_50mm_count"),
                "no_contact_steps": summary.get("no_contact_steps"),
                "error_windows": summary.get("error_windows"),
                "min_gap_mm": None if summary["min_hand_pen_gap_m"] is None else summary["min_hand_pen_gap_m"] * 1000.0,
                "frames_with_contact": summary["frames_with_hand_pen_contact"],
                "contact_segment_frame_counts": summary["contact_segment_frame_counts"],
                "max_raw_action_abs": summary["max_raw_action_abs"],
                "max_processed_action_abs": summary["max_processed_action_abs"],
                "mean_processed_action_abs": summary["mean_processed_action_abs"],
                "processed_saturation_share": summary["processed_saturation_share"],
                "processed_near_clip_share": summary["processed_near_clip_share"],
                "max_mimic_residual_rad": summary["max_mimic_residual_rad"],
                "mean_mimic_residual_rad": summary["mean_mimic_residual_rad"],
                "first_frame_contact_segments": summary["first_frame_contact_segments"],
                "config": summary["config"],
                "result_file": str(out_path),
            }
        )

    aggregation = {}
    for group in sorted({entry["group"] for entry in summaries}):
        entries = [entry for entry in summaries if entry["group"] == group]
        total_frames = sum(entry["steps_run"] for entry in entries)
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
            "frames_total": total_frames,
            "trajectory_frames_total": sum(entry["trajectory_length"] for entry in entries),
            "contact_share": total_contact / total_frames if total_frames else None,
            "mean_saturated_share": (
                sum(e["processed_saturation_share"] for e in entries if e["processed_saturation_share"] is not None)
                / max(1, sum(1 for e in entries if e["processed_saturation_share"] is not None))
            ),
            "mean_near_clip_share": (
                sum(e["processed_near_clip_share"] for e in entries if e["processed_near_clip_share"] is not None)
                / max(1, sum(1 for e in entries if e["processed_near_clip_share"] is not None))
            ),
            "max_mimic_residual_rad": max(e["max_mimic_residual_rad"] for e in entries),
            "clips_below_10mm_max": sum(1 for e in entries if e["max_mm"] <= 10.0),
            "clips_below_50mm_max": sum(1 for e in entries if e["max_mm"] <= 50.0),
            "clips_p95_below_10mm": sum(1 for e in entries if e["p95_mm"] <= 10.0),
            "mean_first150_max_mm": (
                sum(e["first_150_max_mm"] for e in entries if e["first_150_max_mm"] is not None)
                / max(1, sum(1 for e in entries if e["first_150_max_mm"] is not None))
            ),
            "mean_first150_p95_mm": (
                sum(e["first_150_p95_mm"] for e in entries if e["first_150_p95_mm"] is not None)
                / max(1, sum(1 for e in entries if e["first_150_p95_mm"] is not None))
            ),
            "clips_any_over_50mm": sum(1 for e in entries if (e["frames_over_50mm_count"] or 0) > 0),
            "total_frames_over_50mm": sum(e["frames_over_50mm_count"] or 0 for e in entries),
            "total_no_contact_steps": sum(e["no_contact_steps"] or 0 for e in entries),
        }
    result = {
        "label": args.label,
        "policy_onnx": str(args.policy_onnx) if args.policy_onnx else None,
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "failures": failures,
        "groups": aggregation,
        "clips": summaries,
    }
    summary_path = args.out_dir / f"{args.label}.summary.json"
    summary_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nsummary: {summary_path}")
    print(
        f"{'group':30s} {'n':>2s} {'meanMax':>8s} {'meanP95':>8s} {'meanMean':>8s} "
        f"{'minGap':>7s} {'contact':>10s} {'sat':>5s} {'<10/<50':>8s}"
    )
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
