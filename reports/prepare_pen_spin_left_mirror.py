"""Create an isolated left-hand mirror of the right-only pen-spin canonical clip."""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/pen_spin"
DEST = ROOT / "output/pen_spin_left_mirror"
CLIP = "pen_spin_029"


def main() -> None:
    meta = json.loads((SOURCE / "motions" / f"{CLIP}.meta.json").read_text())
    if meta["hands"] != ["right"] or meta["objects"] != ["pen250"]:
        raise ValueError("expected the shipped right-hand pen_spin_029 clip")
    with np.load(SOURCE / "motions" / f"{CLIP}.npz", allow_pickle=False) as data:
        landmarks = np.asarray(data["mediapipe_landmarks_w"]).copy()
        poses = np.asarray(data["object_pose_w"]).copy()
        fps = np.asarray(data["fps"]).copy()
    if landmarks.shape != (231, 1, 21, 3) or poses.shape != (231, 1, 7):
        raise ValueError("unexpected canonical clip shape")

    # Reflection across world Y=0. A reflected rigid transform is S R S,
    # whose determinant remains +1. The shipped pen geometry is Y symmetric.
    reflect = np.diag([1.0, -1.0, 1.0])
    landmarks[..., 1] *= -1
    poses[..., 1] *= -1
    rotation = Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix()
    mirrored = reflect @ rotation @ reflect
    poses[..., 3:7] = Rotation.from_matrix(mirrored).as_quat().reshape(poses.shape[:-1] + (4,))[..., [3, 0, 1, 2]]

    motions = DEST / "motions"
    assets = DEST / "assets"
    motions.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    asset_dir = assets / "pen250"
    if asset_dir.is_symlink():
        raise ValueError(f"asset must be copied into the isolated dataset: {asset_dir}")
    if not asset_dir.exists():
        shutil.copytree(SOURCE / "assets/pen250", asset_dir)
    for filename in ("mesh.stl", "asset.json", "collision.json"):
        if (asset_dir / filename).read_bytes() != (SOURCE / "assets/pen250" / filename).read_bytes():
            raise ValueError(f"isolated asset differs from source: {filename}")
    out = motions / f"{CLIP}.npz"
    if out.exists():
        with np.load(out, allow_pickle=False) as existing:
            if not (
                np.array_equal(existing["mediapipe_landmarks_w"], landmarks)
                and np.array_equal(existing["object_pose_w"], poses)
                and np.array_equal(existing["fps"], fps)
            ):
                raise FileExistsError(f"refusing to overwrite different data at {out}")
    else:
        np.savez_compressed(out, mediapipe_landmarks_w=landmarks, object_pose_w=poses, fps=fps)
    meta["hands"] = ["left"]
    meta["source"] = {"mirror_of": str(SOURCE / "motions" / f"{CLIP}.npz"), "reflection": "world Y=0"}
    meta_path = motions / f"{CLIP}.meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise FileExistsError(f"refusing to overwrite different metadata at {meta_path}")
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
