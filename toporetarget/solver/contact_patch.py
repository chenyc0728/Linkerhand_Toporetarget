"""A source contact on an object surface, expressed in the object frame."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContactPatch:
    point: np.ndarray
    segment: int  # 0 proximal, 1 middle, 2 distal
    normal: np.ndarray | None = None  # outward from object
    layer: str | None = None  # inner, outer, or rim for a bowl
    source_bone: int | None = None
