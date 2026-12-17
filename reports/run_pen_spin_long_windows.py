"""Headless L20 checks across beginning, middle, and end of long pen clips."""

import json
import time
import traceback
from pathlib import Path

from toporetarget.config import load_config
from toporetarget.solver.run import retarget_hand

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output/pen_spin_groups"


def main() -> None:
    config = load_config(ROOT / "toporetarget/robots/linkerhand_l20_left.json")
    status_path = BASE / "results/window_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for group_name in ("03_continuous_multi_axis", "04_stable_grasp_rotation", "05_multi_axis_two_rotations"):
        group = BASE / "left_mirror" / group_name
        for meta_path in sorted((group / "motions").glob("*.meta.json")):
            meta = json.loads(meta_path.read_text())
            clip = meta["clip_id"]
            n = int(meta["frames"])
            if group_name == "04_stable_grasp_rotation":
                windows = [(0, n)]
            else:
                length = 150
                windows = [(start, start + length) for start in sorted({0, (n - length) // 2, n - length})]
            for start, end in windows:
                key = f"{group_name}/{clip}_f{start}_{end}"
                out = BASE / "results" / group_name / f"{clip}_f{start}_{end}_l20_left.npz"
                if out.exists() and out.with_name(out.stem + "_diagnostics.npz").exists():
                    status[key] = {"ok": True, "skipped": True}
                    continue
                print(f"[solve] {key}", flush=True)
                t0 = time.perf_counter()
                try:
                    retarget_hand(config, data=group, clip_id=clip, start=start, max_frames=end - start, out=out)
                    status[key] = {"ok": True, "seconds": round(time.perf_counter() - t0, 2)}
                except Exception as exc:
                    status[key] = {"ok": False, "error": str(exc)}
                    traceback.print_exc()
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                print(f"[done] {key}: {status[key]}", flush=True)


if __name__ == "__main__":
    main()
