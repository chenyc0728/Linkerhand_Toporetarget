"""Small, headless GRAB comparison for the L20 migration report."""

import argparse
from pathlib import Path

from audit_grab_finger_contact import source_finger_contact_patches, source_finger_surface_distances

from toporetarget.config import load_config
from toporetarget.solver.run import retarget_hand

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/linkerhand_l20_poc"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", default="s10_apple_pass_1__00")
    parser.add_argument("--data", type=Path, default=ROOT / "data/grab")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--tag", default="")
    parser.add_argument("--robot", choices=("both", "linkerhand_l20_left", "wujihand2_left"), default="both")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument(
        "--mano-middle-close", action="store_true", help="Experimental MANO middle distal near-contact target"
    )
    parser.add_argument("--middle-target-mm", type=float, default=1.0)
    parser.add_argument(
        "--mano-contact-patches",
        action="store_true",
        help="Experimental: source MANO contact patches anchor L20 distal surfaces",
    )
    parser.add_argument("--patch-weight", type=float, default=2000.0)
    parser.add_argument(
        "--segmented-contact-patches",
        action="store_true",
        help="Use source MANO bone, L20 link, and object surface side",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, config_file in (
        ("linkerhand_l20_left", "linkerhand_l20_left.json"),
        ("wujihand2_left", "wujihand2_left.json"),
    ):
        if args.robot != "both" and name != args.robot:
            continue
        config = load_config(ROOT / "toporetarget/robots" / config_file)
        source_targets = None
        if args.mano_middle_close:
            if name != "linkerhand_l20_left":
                raise ValueError("MANO middle closure experiment is L20-only")
            distances, _, _ = source_finger_surface_distances(args.clip, args.start, args.frames)
            source_targets = [
                {12: args.middle_target_mm / 1000.0} if middle <= 0.006 and min(thumb, index) <= 0.002 else {}
                for thumb, index, middle, _, _ in distances
            ]
            print(f"[poc] middle closure active {sum(bool(x) for x in source_targets)}/{len(source_targets)} frames")
        patch_targets = None
        overrides = list(args.set)
        if args.mano_contact_patches:
            if name != "linkerhand_l20_left" or args.mano_middle_close:
                raise ValueError("MANO contact patch experiment is L20-only and separate from middle closure")
            patch_targets = source_finger_contact_patches(
                args.clip, args.start, args.frames, with_segments=args.segmented_contact_patches
            )
            overrides.append(f"tip_contact.patch_weight={args.patch_weight}")
            print(
                "[poc] source contact patch active frames by finger:",
                [sum(index in row for row in patch_targets) for index in range(5)],
            )
        path = retarget_hand(
            config,
            data=args.data,
            clip_id=args.clip,
            start=args.start,
            max_frames=args.frames,
            overrides=overrides,
            source_surface_targets=source_targets,
            source_contact_patches=patch_targets,
            out=OUT / f"{args.clip}_f{args.start}_{args.start + args.frames}_{name}{args.tag}.npz",
        )
        print(f"[poc] {name}: {path}", flush=True)


if __name__ == "__main__":
    main()
