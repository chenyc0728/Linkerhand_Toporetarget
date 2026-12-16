"""Convert the remaining L20 pen-spin motion groups into the MJLab clip catalog.

Groups 01-03 use the legacy ``pen`` capture asset whose ``asset.json`` has no
``source_to_capture_rotation`` because its mesh frame already has the shaft
along +X (the wuji-mjlab pen tracking frame); groups 04-05 use ``pen250`` with
an explicit rotation.  This script converts all clips of the requested groups
and writes per-group multi-clip recipe files, then verifies every catalog group
through ``resolve_recipe(..., verify_clip_hashes=True)`` and the L20-width
``SingleHandTrackingReader``.  Existing clip files are never overwritten
unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from p5_l20_clip_smoke import CATALOG, OUT, build_clip  # noqa: E402

GROUPS = (
    "01_single_axis",
    "02_continuous_single_axis",
    "03_continuous_multi_axis",
    "04_stable_grasp_rotation",
    "05_multi_axis_two_rotations",
)


def converter_clips(group: str) -> list[str]:
    result_dir = ROOT / "output/pen_spin_groups/full_results" / group
    return sorted(
        path.name.removesuffix("_l20_left_diagnostics.npz")
        for path in result_dir.glob("*_l20_left_diagnostics.npz")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", default=list(GROUPS[:3]))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    args = parser.parse_args()

    report: dict[str, dict] = {}
    for group in args.groups:
        clips = converter_clips(group)
        if not clips:
            raise RuntimeError(f"no diagnostics clips found for {group}")
        converted: list[str] = []
        skipped: list[str] = []
        for clip in clips:
            target = CATALOG / group / f"{clip}.npz"
            if target.exists() and not args.force:
                skipped.append(clip)
            else:
                build_clip(group, clip)
                converted.append(clip)
        recipe_path = OUT / f"recipe_{group}.json"
        if not recipe_path.exists() or args.force:
            recipe_path.write_text(
                json.dumps(
                    {
                        "schema": "wuji_pen_spin_recipe:1",
                        "clips": [f"{group}/{clip}" for clip in clips],
                    },
                    indent=2,
                )
                + "\n"
            )
        index = json.loads((CATALOG / group / "index.json").read_text())
        if index["clip_count"] != len(clips):
            raise RuntimeError(
                f"{group}: catalog has {index['clip_count']} clips, expected {len(clips)}"
            )
        report[group] = {
            "clips": clips,
            "converted": converted,
            "skipped": skipped,
            "recipe": str(recipe_path),
        }
        print(
            f"[{group}] clips={len(clips)} converted={len(converted)} "
            f"skipped={len(skipped)} recipe={recipe_path.name}",
            flush=True,
        )

    if args.verify_all or args.groups == list(GROUPS):
        import numpy as np
        from wuji_mjlab.tasks.pen_spin.mdp.commands import SingleHandTrackingReader
        from wuji_mjlab.tasks.pen_spin.tooling.recipe import resolve_recipe

        verification = {}
        for group in GROUPS:
            recipe_path = OUT / f"recipe_{group}.json"
            if not recipe_path.exists():
                recipe_path.write_text(
                    json.dumps(
                        {
                            "schema": "wuji_pen_spin_recipe:1",
                            "clips": [f"{group}/{clip}" for clip in converter_clips(group)],
                        },
                        indent=2,
                    )
                    + "\n"
                )
            resolved = resolve_recipe(
                recipe_path, clips_root=CATALOG, verify_clip_hashes=True
            )
            clip_set, = resolved.clip_sets
            data = SingleHandTrackingReader(
                clip_set, device="cpu", joint_count=21, link_count=22
            ).read()
            lengths = [int(x) for x in data["trajectory_lengths"].tolist()]
            expected = [
                int(
                    np.load(
                        ROOT
                        / "output/pen_spin_groups/full_results"
                        / group
                        / f"{clip}_l20_left_diagnostics.npz",
                        allow_pickle=False,
                    )["reference_qpos"].shape[0]
                )
                for clip in converter_clips(group)
            ]
            if lengths != expected:
                raise RuntimeError(
                    f"{group}: reader lengths {lengths} != diagnostics {expected}"
                )
            verification[group] = {
                "clip_count": len(lengths),
                "trajectory_lengths": lengths,
                "total_frames": sum(lengths),
                "recipe": recipe_path.name,
            }
            print(
                f"[verify] {group}: {len(lengths)} clips, "
                f"frames={lengths}, total={sum(lengths)}",
                flush=True,
            )
        report["verification"] = verification

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
