"""Headless Wuji right-hand reference for the first clip of each pen-spin group."""

import json
import traceback
from pathlib import Path

from toporetarget.config import load_config
from toporetarget.solver.run import retarget_hand


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output/pen_spin_groups"


def main() -> None:
    config = load_config(ROOT / "toporetarget/robots/wujihand2_right.json")
    status = {}
    for group in sorted((BASE / "original").iterdir()):
        if not group.is_dir():
            continue
        clip = sorted((group / "motions").glob("*.npz"))[0].stem
        out = BASE / "reference" / group.name / f"{clip}_wuji_right.npz"
        if out.exists() and out.with_name(out.stem + "_diagnostics.npz").exists():
            status[group.name] = {"ok": True, "skipped": True}
            continue
        try:
            retarget_hand(config, data=group, clip_id=clip, out=out)
            status[group.name] = {"ok": True, "clip": clip}
        except Exception as exc:
            status[group.name] = {"ok": False, "error": str(exc)}
            traceback.print_exc()
        print(f"[reference] {group.name}: {status[group.name]}", flush=True)
    path = BASE / "reference/status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
