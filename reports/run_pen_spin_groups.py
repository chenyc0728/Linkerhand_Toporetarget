"""Headless full-clip L20 solve for the short pen-spin groups 01 and 02."""

import json
import time
import traceback
from pathlib import Path

from toporetarget.config import load_config
from toporetarget.solver.run import retarget_hand


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output/pen_spin_groups/left_mirror"
OUT = ROOT / "output/pen_spin_groups/results"


def main() -> None:
    cfg = load_config(ROOT / "toporetarget/robots/linkerhand_l20_left.json")
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "run_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for group in sorted(DATA.iterdir()):
        if not group.is_dir() or group.name not in ("01_single_axis", "02_continuous_single_axis"):
            continue
        for clip in sorted((group / "motions").glob("*.npz")):
            key = f"{group.name}/{clip.stem}"
            out = OUT / group.name / f"{clip.stem}_l20_left.npz"
            if out.exists() and out.with_name(out.stem + "_diagnostics.npz").exists():
                print(f"[skip] {key} already solved", flush=True)
                continue
            print(f"[solve] {key}", flush=True)
            started = time.perf_counter()
            try:
                retarget_hand(cfg, data=group, clip_id=clip.stem, out=out)
                status[key] = {"ok": True, "seconds": round(time.perf_counter() - started, 2)}
            except Exception as exc:
                status[key] = {"ok": False, "error": str(exc)}
                traceback.print_exc()
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            print(f"[done] {key}: {status[key]}", flush=True)


if __name__ == "__main__":
    main()
