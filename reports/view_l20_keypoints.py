"""Show L20 mapped points and a source hand surface in viser.

Example:
    python reports/view_l20_keypoints.py --result output/linkerhand_l20_poc/CLIP.npz
    python reports/view_l20_keypoints.py --source-mano-proxy --result output/pen_spin_groups/results/...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from source_mano_proxy import ManoKeypointProxy

from toporetarget.config import load_config
from toporetarget.datasets.import_hoi import hand_points
from toporetarget.datasets.mano_model import ManoModel
from toporetarget.datasets.readers import reader
from toporetarget.solver.hand import HandSpec
from toporetarget.viewer import BrowserViewer, clip_id_of, load_clip, playback_model, set_frame

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "toporetarget/robots/linkerhand_l20_left.json"
TIP_INDICES = (4, 8, 12, 16, 20)
DEFAULT_RAW = Path("/home/chenyc/Documents/grab")
DEFAULT_MANO = Path("/home/chenyc/.cache/toporetarget/mano")


def reconstruct_mano(clip, result: Path, raw: Path, mano_dir: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample raw GRAB MANO vertices exactly as canonical keypoints were sampled."""
    with np.load(result, allow_pickle=False) as data:
        canonical_rel = Path(str(data["source_data"].item()))
    meta = json.loads((ROOT / "data/grab" / canonical_rel).with_suffix(".meta.json").read_text())
    source = meta["source"]
    if source["dataset"] != "grab" or clip.hands[0].side != "left":
        raise ValueError("MANO mesh overlay currently supports left-hand GRAB results")
    recording = reader("grab").load(raw, source["unit"])
    raw_start = int(source["source_frames"][0])
    target_times = recording.times[raw_start] + clip.hands[0].frame_ids / clip.fps
    upper = np.searchsorted(recording.times, target_times, side="left")
    upper = np.clip(upper, 1, len(recording.times) - 1)
    lower = upper - 1
    rows = np.unique(np.concatenate((lower, upper)))
    keypoints_raw, vertices_raw = hand_points(recording.hands["left"], "left", rows, str(mano_dir))
    lo = np.searchsorted(rows, lower)
    hi = np.searchsorted(rows, upper)
    alpha = ((target_times - recording.times[lower]) / (recording.times[upper] - recording.times[lower]))[:, None, None]
    keypoints = (1 - alpha) * keypoints_raw[lo] + alpha * keypoints_raw[hi]
    vertices = (1 - alpha) * vertices_raw[lo] + alpha * vertices_raw[hi]
    rotate = recording.to_zup.T
    object_name = source["object_ids"][0]
    first_object_xy = (recording.object_poses[object_name][raw_start, :3, 3] @ rotate)[:2]
    keypoints = keypoints @ rotate
    vertices = vertices @ rotate
    keypoints[..., :2] -= first_object_xy
    vertices[..., :2] -= first_object_xy
    mismatch = np.linalg.norm(keypoints - clip.hands[0].landmarks_w, axis=-1)
    max_error = float(mismatch.max())
    if max_error > 0.001:
        raise ValueError(f"reconstructed MANO points differ from displayed blue points by {1000 * max_error:.2f} mm")
    faces = ManoModel.load("left", mano_dir).faces.astype(np.uint32)
    return vertices.astype(np.float32), faces, max_error


def mapped_points(model: mujoco.MjModel, data: mujoco.MjData, spec: HandSpec) -> tuple[np.ndarray, list[str]]:
    """World positions of exactly the 21 points used by the L20 point mapper."""
    positions = np.empty((21, 3), dtype=np.float64)
    names = []
    for index, name in spec.keypoint_targets().items():
        if index in TIP_INDICES:
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
            if site_id < 0:
                raise ValueError(f"missing tip site {name}")
            positions[index] = data.site_xpos[site_id]
        else:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                raise ValueError(f"missing mapped body {name}")
            positions[index] = data.xpos[body_id]
        names.append(f"{index:02d} {name}")
    return positions, names


class L20KeypointViewer(BrowserViewer):
    def __init__(self, result: Path, args: argparse.Namespace):
        self.spec = HandSpec.from_config(load_config(CONFIG))
        self.robot_clouds = []
        self.robot_labels = []
        self.mano_vertices = args.mano_vertices
        self.mano_faces = args.mano_faces
        self.source_surface_label = args.source_surface_label
        self.mano_mesh = None
        super().__init__({clip_id_of(result): [result]}, args)

    def _build_gui(self) -> None:
        super()._build_gui()
        with self.server.gui.add_folder("L20 mapped points"):
            self.show_robot_points = self.server.gui.add_checkbox("Show robot mapped points", initial_value=True)
            self.show_point_labels = self.server.gui.add_checkbox("Show index and body/site labels", initial_value=True)
            self.server.gui.add_markdown(
                "Blue: original MANO. Green: L20 wrist body origin. "
                "Yellow: L20 finger body origins. Magenta: L20 fingertip sites. "
                "The markers show solver points, not mesh centers or calibrated tactile centers."
            )
        self.show_robot_points.on_update(lambda _: self._apply_visibility())
        self.show_point_labels.on_update(lambda _: self._apply_visibility())
        with self.server.gui.add_folder("Source MANO mesh"):
            self.show_mano_mesh = self.server.gui.add_checkbox(f"Show {self.source_surface_label}", initial_value=True)
            if self.args.source_mano_proxy:
                self.server.gui.add_markdown(
                    "Cyan: estimated MANO-template surface driven by the blue captured keypoints. "
                    "The pen capture has no original MANO pose or mesh; this surface is not ground truth."
                )
            else:
                self.server.gui.add_markdown(
                    "Cyan: original fitted MANO left hand, aligned to the blue GRAB source landmarks."
                )
        self.show_mano_mesh.on_update(lambda _: self._apply_visibility())

    def _load(self, index: int) -> None:
        super()._load(index)
        model, data = self.playback.model, self.playback.data
        points, names = mapped_points(model, data, self.spec)
        scene = self.server.scene
        self.robot_clouds = [
            scene.add_point_cloud(
                "/world/l20_points/wrist",
                points=points[[0]].astype(np.float32),
                colors=(50, 230, 90),
                point_size=0.012,
                point_shape="circle",
                precision="float32",
            ),
            scene.add_point_cloud(
                "/world/l20_points/joints",
                points=points[[i for i in range(1, 21) if i not in TIP_INDICES]].astype(np.float32),
                colors=(255, 205, 30),
                point_size=0.010,
                point_shape="circle",
                precision="float32",
            ),
            scene.add_point_cloud(
                "/world/l20_points/tips",
                points=points[list(TIP_INDICES)].astype(np.float32),
                colors=(255, 50, 200),
                point_size=0.012,
                point_shape="circle",
                precision="float32",
            ),
        ]
        self.robot_labels = [
            scene.add_label(
                f"/world/l20_points/label_{i}", text=names[i], position=points[i].copy(), font_screen_scale=0.7
            )
            for i in range(21)
        ]
        self.mano_mesh = scene.add_mesh_simple(
            "/world/source_mano/mesh",
            vertices=self.mano_vertices[0],
            faces=self.mano_faces,
            color=(60, 200, 255),
            opacity=0.35,
            side="double",
            cast_shadow=False,
        )
        self._apply_visibility()
        print("[L20 keypoints] green=wrist body origin, yellow=finger body origins, magenta=tip sites")
        for name in names:
            print("[L20 keypoints]", name)

    def _apply_visibility(self) -> None:
        super()._apply_visibility()
        for cloud in self.robot_clouds:
            cloud.visible = bool(self.show_robot_points.value)
        for label in self.robot_labels:
            label.visible = bool(self.show_robot_points.value and self.show_point_labels.value)
        if self.mano_mesh is not None:
            self.mano_mesh.visible = bool(self.show_mano_mesh.value)

    def _render(self, frame: int) -> None:
        super()._render(frame)
        points, _ = mapped_points(self.playback.model, self.playback.data, self.spec)
        self.robot_clouds[0].points = points[[0]].astype(np.float32)
        self.robot_clouds[1].points = points[[i for i in range(1, 21) if i not in TIP_INDICES]].astype(np.float32)
        self.robot_clouds[2].points = points[list(TIP_INDICES)].astype(np.float32)
        for index, label in enumerate(self.robot_labels):
            label.position = points[index].copy()
        if self.mano_mesh is not None:
            self.mano_mesh.remove()
        self.mano_mesh = self.server.scene.add_mesh_simple(
            "/world/source_mano/mesh",
            vertices=self.mano_vertices[frame],
            faces=self.mano_faces,
            color=(60, 200, 255),
            opacity=0.35,
            side="double",
            cast_shadow=False,
            visible=bool(self.show_mano_mesh.value),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True, help="L20 left retarget result .npz")
    parser.add_argument("--data", type=Path, help="Canonical dataset root for an isolated collision asset variant")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--frame", type=int, default=0, help="Frame printed in --dry-run mode")
    parser.add_argument("--dry-run", action="store_true", help="Print point coordinates without opening viser")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="Read-only original GRAB dataset root")
    parser.add_argument("--mano-dir", type=Path, default=DEFAULT_MANO, help="Read-only MANO model directory")
    parser.add_argument(
        "--source-mano-proxy",
        action="store_true",
        help="Estimate a MANO-template surface from source 21 keypoints (pen capture has no MANO mesh)",
    )
    args = parser.parse_args()
    args.result = args.result.resolve()
    clip = load_clip([args.result], args.data)
    if len(clip.hands) != 1 or clip.hands[0].robot_name != "linkerhand_l20_left":
        parser.error("--result must contain one linkerhand_l20_left hand")
    spec = HandSpec.from_config(load_config(CONFIG))
    if args.source_mano_proxy:
        if clip.hands[0].side != "left" or clip.hands[0].landmarks_w is None:
            parser.error("--source-mano-proxy needs one left hand with 21 source keypoints")
        proxy = ManoKeypointProxy(ManoModel.load("left", args.mano_dir))
        args.mano_vertices = proxy.sequence(clip.hands[0].landmarks_w)
        args.mano_faces = proxy.faces
        args.source_surface_label = "estimated MANO-template source surface"
        print(
            f"[source proxy] {len(args.mano_vertices)} frames, {len(args.mano_vertices[0])} vertices/frame; "
            "estimated from captured 21 keypoints, not an original MANO mesh"
        )
    else:
        args.mano_vertices, args.mano_faces, max_error = reconstruct_mano(clip, args.result, args.raw, args.mano_dir)
        args.source_surface_label = "original fitted MANO source mesh"
        print(
            f"[MANO] {len(args.mano_vertices)} frames, {len(args.mano_vertices[0])} vertices/frame; "
            f"max mesh-keypoint alignment error {1000 * max_error:.4f} mm"
        )
    if args.dry_run:
        if not 0 <= args.frame < clip.n_frames:
            parser.error(f"--frame must be in [0, {clip.n_frames})")
        playback = playback_model(clip)
        set_frame(playback, clip, args.frame)
        points, names = mapped_points(playback.model, playback.data, spec)
        for name, point in zip(names, points, strict=True):
            print(f"{name:28s} {point[0]: .6f} {point[1]: .6f} {point[2]: .6f}")
        return
    args.play = False
    args.loop = True
    args.show_object = True
    args.show_source_landmarks = True
    args.show_contact_links = False
    args.camera_distance = 0.6
    L20KeypointViewer(args.result, args).run()


if __name__ == "__main__":
    main()
