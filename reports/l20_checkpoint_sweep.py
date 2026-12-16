"""Watch a training run and evaluate stage checkpoints as they are saved.

For each requested iteration this script waits for ``model_<it>.pt`` in the run
directory, exports it to ``l20_policy_iter<it>.onnx`` (copying the checkpoint to
a temporary export directory so the run directory's own derived files are not
touched), and runs ``l20_eval_batch.py`` on the selected clips.  Existing ONNX
files and evaluation results are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/p5_l20_clip"
GROUPS = (
    "01_single_axis",
    "02_continuous_single_axis",
    "03_continuous_multi_axis",
    "04_stable_grasp_rotation",
    "05_multi_axis_two_rotations",
)
DEFAULT_GROUPS = (
    "04_stable_grasp_rotation",
    "05_multi_axis_two_rotations",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--iterations",
        nargs="+",
        type=int,
        default=[2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
    )
    parser.add_argument(
        "--all-groups-iterations",
        nargs="*",
        type=int,
        default=[4000, 6000, 10000],
    )
    parser.add_argument("--label-prefix", default="iter")
    parser.add_argument("--onnx-name-prefix", default="l20_policy_iter")
    parser.add_argument("--residual-clip", nargs=2, type=float, default=None)
    parser.add_argument("--capsule-proxy", action="store_true")
    parser.add_argument("--capsule-skip-metacarpals", action="store_true")
    parser.add_argument("--onnx-dir", type=Path, default=OUT)
    parser.add_argument("--eval-out-dir", type=Path, default=OUT / "eval_full")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--poll-s", type=float, default=30.0)
    parser.add_argument("--timeout-s", type=float, default=7 * 3600.0)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"run dir not found: {run_dir}")
    args.eval_out_dir.mkdir(parents=True, exist_ok=True)
    args.onnx_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("XDG_CACHE_HOME", str(OUT / "cache"))
    env.setdefault("TMPDIR", str(OUT))
    env.setdefault(
        "WARP_CACHE_PATH", str(OUT / "cache/warp")
    )
    env.setdefault(
        "TORCHINDUCTOR_CACHE_DIR", str(OUT / "cache/torch")
    )
    env.setdefault(
        "MPLCONFIGDIR", str(OUT / "cache/matplotlib")
    )

    started = time.time()
    for iteration in args.iterations:
        checkpoint = run_dir / f"model_{iteration}.pt"
        while not checkpoint.is_file():
            if time.time() - started > args.timeout_s:
                print(f"[timeout] waiting for {checkpoint}", flush=True)
                return
            time.sleep(args.poll_s)
        onnx_path = args.onnx_dir / f"{args.onnx_name_prefix}{iteration}.onnx"
        if not onnx_path.is_file():
            temp = OUT / f"export_tmp_{args.label_prefix}{iteration}"
            (temp / "params").mkdir(parents=True, exist_ok=True)
            for name in ("agent.yaml", "env.yaml"):
                src = run_dir / "params" / name
                if src.is_file():
                    shutil.copy2(src, temp / "params" / name)
            temp_ckpt = temp / checkpoint.name
            shutil.copy2(checkpoint, temp_ckpt)
            log_path = temp / "export.log"
            print(f"[export] iter {iteration} -> {onnx_path.name}", flush=True)
            with log_path.open("w") as log:
                result = subprocess.run(
                    [sys.executable, "-m", "wuji_mjlab.rl.onnx_export", str(temp_ckpt)],
                    cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            if result.returncode != 0:
                print(f"[export failed] iter {iteration} rc={result.returncode}", flush=True)
                shutil.rmtree(temp, ignore_errors=True)
                continue
            shutil.move(str(temp / "policy.onnx"), str(onnx_path))
            config_src = temp / "config.json"
            if config_src.is_file():
                shutil.move(
                    str(config_src),
                    str(args.onnx_dir / f"{args.onnx_name_prefix}{iteration}.config.json"),
                )
            shutil.rmtree(temp, ignore_errors=True)
        label = f"{args.label_prefix}{iteration}_full"
        summary_path = args.eval_out_dir / f"{label}.summary.json"
        if summary_path.is_file():
            print(f"[eval] iter {iteration} already evaluated ({summary_path.name})", flush=True)
            continue
        groups = (
            list(GROUPS)
            if iteration in args.all_groups_iterations
            else list(DEFAULT_GROUPS)
        )
        cmd = [
            sys.executable,
            str(ROOT / "reports" / "l20_eval_batch.py"),
            "--label", label,
            "--policy-onnx", str(onnx_path),
            "--groups", *groups,
            "--workers", str(args.workers),
        ]
        if args.residual_clip is not None:
            cmd += ["--residual-clip", *map(str, args.residual_clip)]
        if args.capsule_proxy:
            cmd.append("--capsule-proxy")
        if args.capsule_skip_metacarpals:
            cmd.append("--capsule-skip-metacarpals")
        if args.summary_only:
            cmd.append("--summary-only")
        print(f"[eval] iter {iteration}: groups={groups}", flush=True)
        with (args.eval_out_dir / f"{label}.driver.log").open("w") as log:
            result = subprocess.run(
                cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT
            )
        print(f"[eval] iter {iteration} done rc={result.returncode}", flush=True)


if __name__ == "__main__":
    main()
