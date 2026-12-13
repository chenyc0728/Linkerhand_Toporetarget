"""Mirror one imported right-hand pen capture into an isolated left-hand dataset."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Imported right-hand canonical group")
    parser.add_argument("out", type=Path, help="Fresh isolated left-hand canonical group")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    clips = sorted((source / "motions").glob("*.npz"))
    if not clips:
        raise ValueError(f"no canonical clips in {source}")
    reflect = np.diag([1.0, -1.0, 1.0])
    (out / "motions").mkdir(parents=True)
    shutil.copytree(source / "assets", out / "assets")
    for path in clips:
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        if meta["hands"] != ["right"] or len(meta["objects"]) != 1:
            raise ValueError(f"expected one right hand and one object: {path}")
        with np.load(path, allow_pickle=False) as data:
            landmarks = np.asarray(data["mediapipe_landmarks_w"]).copy()
            pose = np.asarray(data["object_pose_w"]).copy()
            fps = np.asarray(data["fps"]).copy()
        if landmarks.ndim != 4 or landmarks.shape[1:] != (1, 21, 3) or pose.shape != (len(landmarks), 1, 7):
            raise ValueError(f"unexpected canonical shape: {path}")
        landmarks[..., 1] *= -1
        pose[..., 1] *= -1
        rotation = Rotation.from_quat(pose[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix()
        mirror_rotation = reflect @ rotation @ reflect
        pose[..., 3:7] = Rotation.from_matrix(mirror_rotation).as_quat().reshape(pose.shape[:-1] + (4,))[..., [3, 0, 1, 2]]
        np.savez_compressed(out / "motions" / path.name,
                            mediapipe_landmarks_w=landmarks, object_pose_w=pose, fps=fps)
        meta["hands"] = ["left"]
        meta["source"] = {"mirror_of": str(path), "reflection": "world Y=0",
                          "original_source": meta.get("source")}
        (out / "motions" / path.with_suffix(".meta.json").name).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"mirrored {len(clips)} clips to {out}")


if __name__ == "__main__":
    main()
