"""Approximate MANO-template skin driven by captured 21 hand keypoints.

The pen-spin capture has no MANO pose or shape parameters. This is an
estimated display surface, never a recovered ground-truth MANO mesh.
"""

import numpy as np

from toporetarget.datasets.mano_model import MEDIAPIPE_FROM_MANO, ManoModel, mediapipe_keypoints


_DISTAL_TIPS = {3: 8, 6: 12, 9: 20, 12: 16, 15: 4}


def _frame(axis: np.ndarray, palm_normal: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    secondary = palm_normal - axis * float(axis @ palm_normal)
    if np.linalg.norm(secondary) < 1e-9:
        # Degenerate near-collinearity: select a stable orthogonal fallback.
        seed = np.eye(3)[int(np.argmin(np.abs(axis)))]
        secondary = seed - axis * float(axis @ seed)
    secondary /= np.linalg.norm(secondary)
    third = np.cross(axis, secondary)
    return np.stack((axis, secondary, third), axis=1)


class ManoKeypointProxy:
    """Pose the neutral left MANO template by rigid per-bone keypoint frames."""

    def __init__(self, model: ManoModel):
        if model.side != "left":
            raise ValueError("the L20 source proxy requires MANO_LEFT")
        joints, vertices = model.forward(np.zeros((1, 3)), np.zeros((1, 45)))
        self.joints = joints[0]
        self.vertices = vertices[0]
        self.keypoints = mediapipe_keypoints(joints, vertices)[0]
        self.weights = model.weights
        self.faces = model.faces.astype(np.uint32)
        self.mp_joint = np.empty(16, dtype=np.intp)
        for mp_index, mano_joint in enumerate(MEDIAPIPE_FROM_MANO):
            if mano_joint < 16:
                self.mp_joint[mano_joint] = mp_index
        self.children = {}
        for bone in range(1, 16):
            self.children[int(model.parents[bone])] = bone

    def pose(self, keypoints: np.ndarray) -> np.ndarray:
        """Return one estimated 778-vertex surface in the keypoints' world frame."""
        keypoints = np.asarray(keypoints, dtype=np.float64)
        if keypoints.shape != (21, 3) or not np.isfinite(keypoints).all():
            raise ValueError("source keypoints must be finite (21,3)")
        target_joints = keypoints[self.mp_joint]
        source_palm_normal = np.cross(self.keypoints[5] - self.keypoints[0],
                                      self.keypoints[17] - self.keypoints[0])
        target_palm_normal = np.cross(keypoints[5] - keypoints[0], keypoints[17] - keypoints[0])
        source_root = _frame(self.keypoints[9] - self.keypoints[0], source_palm_normal)
        target_root = _frame(keypoints[9] - keypoints[0], target_palm_normal)
        root_rotation = target_root @ source_root.T
        palm_width_ratio = np.linalg.norm(keypoints[5] - keypoints[17]) / max(
            np.linalg.norm(self.keypoints[5] - self.keypoints[17]), 1e-12)
        result = np.zeros_like(self.vertices)
        for bone in range(16):
            if bone == 0:
                transformed = target_joints[0] + palm_width_ratio * (
                    (self.vertices - self.joints[0]) @ root_rotation.T)
            else:
                child = self.children.get(bone)
                target_child = keypoints[_DISTAL_TIPS[bone]] if child is None else target_joints[child]
                source_child = self.keypoints[_DISTAL_TIPS[bone]] if child is None else self.joints[child]
                source_axis = source_child - self.joints[bone]
                target_axis = target_child - target_joints[bone]
                rest_frame = _frame(source_axis, source_palm_normal)
                capture_frame = _frame(target_axis, target_palm_normal)
                rotation = capture_frame @ rest_frame.T
                length_ratio = np.linalg.norm(target_axis) / max(np.linalg.norm(source_axis), 1e-12)
                delta = self.vertices - self.joints[bone]
                direction = rest_frame[:, 0]
                delta = delta + (length_ratio - 1) * (delta @ direction)[:, None] * direction
                transformed = target_joints[bone] + delta @ rotation.T
            result += self.weights[:, bone, None] * transformed
        return result.astype(np.float32)

    def sequence(self, keypoints: np.ndarray) -> np.ndarray:
        return np.stack([self.pose(frame) for frame in keypoints])
