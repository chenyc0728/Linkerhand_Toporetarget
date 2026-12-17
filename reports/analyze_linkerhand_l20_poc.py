"""Summarize the small headless GRAB PoC without loading a viewer."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from toporetarget.config import load_config
from toporetarget.solver.coupling import JointCoupling
from toporetarget.solver.hand import HandSpec
from toporetarget.solver.selfcol import distal_mesh_pairs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/linkerhand_l20_poc"


def summarize(path: Path, hand: HandSpec) -> dict:
    with np.load(path, allow_pickle=False) as data:
        q = data["qpos_solver"]
        tips = data["tip_error_m"] * 1000
        contact = data["link_object_contact"]
        names = data["link_names"].tolist()
        model = mujoco.MjModel.from_xml_path(str(hand.hand_xml))
        lower, upper = model.jnt_range[:, 0], model.jnt_range[:, 1]
        fingers = q[:, 6:]
        gap = np.minimum(fingers - lower, upper - fingers)
        near_limit = gap <= 0.01 * (upper - lower)
        coupling = JointCoupling.from_model(model)
        mimic_error = (
            float(np.max(np.abs(fingers - (fingers[:, coupling.independent] @ coupling.lift.T + coupling.offset))))
            if coupling is not None
            else None
        )
        hits = sorted(
            ((str(names[i]), int(contact[:, i].sum())) for i in range(len(names)) if contact[:, i].any()),
            key=lambda row: -row[1],
        )
        summary = {
            "robot": hand.name,
            "frames": int(len(q)),
            "solver_qpos_shape": list(q.shape),
            "mimic_max_error_rad": mimic_error,
            "joint_limit_violations": int(np.count_nonzero(gap < -1e-8)),
            "joint_near_limit_fraction": float(near_limit.mean()),
            "near_limit_joint_counts": {
                str(name): int(count)
                for name, count in zip(hand.joint_names, near_limit.sum(axis=0), strict=True)
                if count
            },
            "max_finger_step_rad": float(np.max(np.abs(np.diff(fingers, axis=0)))),
            "tip_error_mean_mm": float(tips.mean()),
            "tip_error_p95_mm": float(np.percentile(tips, 95)),
            "tip_error_max_mm": float(tips.max()),
            "tip_error_by_finger_mm": dict(
                zip((f.name for f in hand.fingers), tips.mean(axis=0).tolist(), strict=True)
            ),
            "contact_frames_fraction": float(data["contact_frames_frac"][0]),
            "contact_links_frames": hits,
            "hand_object_penetration_max_mm": float(data["hand_object_penetration_mm"].max()),
            "selfcol_before_min_mm": float(data["selfcol_phi_before_m"].min() * 1000),
            "selfcol_after_min_mm": float(data["selfcol_phi_after_m"].min() * 1000),
            "selfcol_windows": int(data["selfcol_windows"][0]),
            "selfcol_iters": int(data["selfcol_iters"][0]),
            "warmup_stalls": int(data["metric_warmup_stalls"].sum()),
            "s2_stalls": int(data["metric_s2_stalls"].sum()),
            "warmup_shrinks": int(data["metric_warmup_shrinks"].sum()),
            "s2_shrinks": int(data["metric_s2_shrinks"].sum()),
        }
        if hand.name == "linkerhand_l20_left":
            pairs = distal_mesh_pairs(model, hand)
            state = mujoco.MjData(model)
            minima: dict[tuple[str, str], float] = {}
            negative_counts: dict[tuple[str, str], int] = {}
            negative_frames = 0
            for frame in fingers:
                state.qpos[:] = frame
                mujoco.mj_forward(model, state)
                frame_min = np.inf
                for geom_a, geom_b in pairs:
                    key = tuple(
                        sorted((model.body(model.geom_bodyid[geom_a]).name, model.body(model.geom_bodyid[geom_b]).name))
                    )
                    distance = float(mujoco.mj_geomDistance(model, state, geom_a, geom_b, 0.2, np.zeros(6)))
                    minima[key] = min(minima.get(key, np.inf), distance)
                    frame_min = min(frame_min, distance)
                    if distance < 0:
                        negative_counts[key] = negative_counts.get(key, 0) + 1
                negative_frames += frame_min < 0
            summary["retained_distal_pair_min_mm"] = 1000 * min(minima.values())
            summary["retained_distal_negative_frames"] = negative_frames
            summary["retained_distal_negative_pairs"] = [
                {"links": list(key), "min_mm": 1000 * minima[key], "frames": count}
                for key, count in sorted(negative_counts.items())
            ]
        return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="", help="Only diagnostics whose filename ends in this tag")
    parser.add_argument("--output", type=Path, default=OUT / "metrics.json")
    args = parser.parse_args()
    rows = []
    for path in sorted(OUT.glob("*_diagnostics.npz")):
        if args.tag and not path.name.endswith(f"{args.tag}_diagnostics.npz"):
            continue
        robot = "linkerhand_l20_left" if "linkerhand_l20_left" in path.name else "wujihand2_left"
        hand = HandSpec.from_config(load_config(ROOT / "toporetarget/robots" / f"{robot}.json"))
        row = summarize(path, hand)
        row["file"] = path.name
        rows.append(row)
    target = args.output
    target.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
