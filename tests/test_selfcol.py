"""The self-collision pass: a crossing of two fingers is measured as penetration and removed."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from toporetarget.config import load_config
from toporetarget.solver.hand import HandSpec
from toporetarget.solver.selfcol import ExactDistalClearance, optimize_trajectory
from toporetarget.solver.settings import SelfColConfig


def test_removes_a_finger_crossing(right_hand):
    model = mujoco.MjModel.from_xml_path(str(right_hand.hand_xml))
    lo, hi = model.jnt_range[:, 0], model.jnt_range[:, 1]
    names = list(right_hand.joint_names)
    q = (lo + hi) / 2
    q[names.index("r_index_finger_mcp_abd")] = lo[names.index("r_index_finger_mcp_abd")]
    q[names.index("r_middle_finger_mcp_abd")] = hi[names.index("r_middle_finger_mcp_abd")]
    q_ref = np.repeat(q[None], 4, axis=0)

    q_clean, info = optimize_trajectory(q_ref, hand=right_hand)

    assert info["phi_before"].min() < -5e-3
    assert info["phi_after"].min() >= -1e-6
    assert q_clean.shape == q_ref.shape
    assert np.all(q_clean >= lo - 1e-9) and np.all(q_clean <= hi + 1e-9)


def test_l20_retains_distal_nonadjacent_pair():
    hand = HandSpec.from_config(load_config("toporetarget/robots/linkerhand_l20_left.json"))
    pairs = {frozenset(pair) for pair in hand.distal_collision_pairs()}
    assert len(pairs) == 90
    assert frozenset(("thumb_distal", "index_middle")) in pairs
    assert frozenset(("ring_distal", "thumb_proximal")) in pairs
    assert frozenset(("pinky_distal", "thumb_proximal")) in pairs
    assert frozenset(("index_distal", "index_middle")) not in pairs


def test_l20_exact_mesh_clearance_has_positive_target_gap():
    hand = HandSpec.from_config(load_config("toporetarget/robots/linkerhand_l20_left.json"))
    clearance = ExactDistalClearance(hand, SelfColConfig(exact_clearance_m=1e-4), hand.nq)
    assert len(clearance.pairs) == 90
    assert clearance.spec.tol == -1e-4
    with pytest.raises(ValueError, match="exact_clearance_m"):
        SelfColConfig(exact_clearance_m=-1e-4)
