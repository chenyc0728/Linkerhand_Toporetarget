"""Read-only, per-finger MANO surface proximity audit for a canonical GRAB window."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from toporetarget.datasets.import_hoi import hand_points
from toporetarget.datasets.mano_model import ManoModel
from toporetarget.datasets.readers import reader

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/home/chenyc/Documents/grab')
MANO = Path('/home/chenyc/.cache/toporetarget/mano')
FINGERS = {'thumb': (13, 14, 15), 'index': (1, 2, 3), 'middle': (4, 5, 6),
           'ring': (10, 11, 12), 'pinky': (7, 8, 9)}


def source_finger_surface_distances(clip_id: str, start: int, frames: int):
    base = ROOT / 'data/grab/motions' / clip_id
    meta = json.loads(base.with_suffix('.meta.json').read_text())
    source = meta['source']
    recording = reader('grab').load(RAW, source['unit'])
    mesh = reader('grab').load_mesh(RAW, source['object_ids'][0])
    samples, _ = trimesh.sample.sample_surface(mesh, 50000, seed=0)
    tree = cKDTree(np.concatenate((mesh.vertices, samples)))
    model = ManoModel.load('left', MANO)
    assignment = np.argmax(model.weights, axis=1)
    # Include vertices assigned to any of the three phalanges; exclude palm.
    groups = {name: np.isin(assignment, bones) for name, bones in FINGERS.items()}
    offset, _ = source['source_frames']
    target_times = recording.times[offset] + (start + np.arange(frames)) / meta['fps']
    rows = np.rint(target_times * source['source_fps']).astype(int)
    _, vertices = hand_points(recording.hands['left'], 'left', rows, str(MANO))
    poses = recording.object_poses[source['object_ids'][0]][rows]
    distances = np.empty((frames, len(FINGERS)))
    regions = []
    for t in range(frames):
        local = (vertices[t] - poses[t, :3, 3]) @ poses[t, :3, :3]
        for f, mask in enumerate(groups.values()):
            distances[t, f] = tree.query(local[mask])[0].min()
        finger_vertices = np.flatnonzero(groups['middle'])
        nearest = tree.query(local[finger_vertices])[0].argmin()
        middle_vertex = finger_vertices[nearest]
        regions.append(int(assignment[middle_vertex]))
    return distances, rows, regions


def source_finger_contact_patches(clip_id: str, start: int, frames: int,
                                  threshold_m: float = 0.002) -> list[dict[int, np.ndarray]]:
    """Object-local nearest visual-surface patch for genuinely near MANO fingers."""
    base = ROOT / 'data/grab/motions' / clip_id
    meta = json.loads(base.with_suffix('.meta.json').read_text())['source']
    recording = reader('grab').load(RAW, meta['unit'])
    mesh = reader('grab').load_mesh(RAW, meta['object_ids'][0])
    samples, _ = trimesh.sample.sample_surface(mesh, 50000, seed=0)
    tree = cKDTree(np.concatenate((mesh.vertices, samples)))
    assignment = np.argmax(ManoModel.load('left', MANO).weights, axis=1)
    rows = np.rint((recording.times[meta['source_frames'][0]] +
                    (start + np.arange(frames)) / 50.0) * meta['source_fps']).astype(int)
    _, vertices = hand_points(recording.hands['left'], 'left', rows, str(MANO))
    poses = recording.object_poses[meta['object_ids'][0]][rows]
    output = []
    for t in range(frames):
        local = (vertices[t] - poses[t, :3, 3]) @ poses[t, :3, :3]
        active = {}
        for index, bones in enumerate(FINGERS.values()):
            mask = np.isin(assignment, bones)
            distance, sample = tree.query(local[mask])
            nearest = int(np.argmin(distance))
            if distance[nearest] <= threshold_m:
                active[index] = np.asarray(tree.data[sample[nearest]]).copy()
        output.append(active)
    return output


def audit(clip_id: str, start: int, frames: int):
    distances, rows, regions = source_finger_surface_distances(clip_id, start, frames)
    print('raw rows', rows.tolist())
    print('finger min mm', dict(zip(FINGERS, np.round(1000 * distances.min(axis=0), 2))))
    for threshold in (0.002, 0.005, 0.01):
        print('near', threshold, dict(zip(FINGERS, (distances <= threshold).sum(axis=0).tolist())))
    print('per-frame mm', np.round(1000 * distances, 2).tolist())
    print('middle nearest MANO bone', regions)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('clip')
    p.add_argument('start', type=int)
    p.add_argument('--frames', type=int, default=20)
    args = p.parse_args()
    audit(args.clip, args.start, args.frames)
