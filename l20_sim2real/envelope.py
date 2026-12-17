"""Inspect fake targets against the simulation XML's joint ranges."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    joints = {
        j.attrib["name"]: [float(x) for x in j.attrib["range"].split()]
        for j in ET.parse(args.xml).iter("joint")
        if "range" in j.attrib and "name" in j.attrib
    }
    with args.log.open(encoding="utf-8") as f:
        manifest = json.loads(next(f))
        rows = [row for line in f if (row := json.loads(line))["type"] == "tick"]
    names = manifest["active_joint_names"]
    limits = np.array([joints[name] for name in names])
    targets = np.array([row["target"] for row in rows])
    below = np.maximum(limits[:, 0] - targets, 0)
    above = np.maximum(targets - limits[:, 1], 0)
    excursions = np.maximum(below, above)
    saturated = np.abs([row["residual"] for row in rows]) >= 0.599999
    speeds = np.abs(np.diff(targets, axis=0)) / manifest["dt"]
    print(
        json.dumps(
            dict(
                clip=manifest["clip"],
                model=manifest["model"],
                ticks=len(rows),
                residual_saturated_fraction=float(saturated.mean()),
                ticks_outside_sim_joint_range=int(np.any(excursions > 0, axis=1).sum()),
                target_elements_outside_fraction=float((excursions > 0).mean()),
                max_excursion_rad=float(excursions.max()),
                peak_target_speed_rad_s=float(speeds.max()) if len(speeds) else 0.0,
                per_axis={
                    name: dict(
                        min_rad=float(targets[:, i].min()),
                        max_rad=float(targets[:, i].max()),
                        max_excursion_rad=float(excursions[:, i].max()),
                    )
                    for i, name in enumerate(names)
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
