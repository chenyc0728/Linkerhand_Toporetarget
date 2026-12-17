"""The optional source contact gate and robot fingertip surface-distance query."""

from __future__ import annotations

import numpy as np
import trimesh

from toporetarget.solver.materialize import FloatingSceneFK
from toporetarget.solver.model import MuJoCoFloatingHandModel
from toporetarget.solver.qp import build_contact_patch_cost, build_tip_contact_cost


def test_tip_contact_probe_uses_object_surface(right_hand, pen_dataset):
    mesh_path = pen_dataset / "assets/pen250/mesh.stl"
    hand = MuJoCoFloatingHandModel(right_hand)
    hand.inject_object_meshes([str(mesh_path)], source_tip_probes=True)
    q = hand.get_default_qpos()
    hand.forward(q)
    tip = hand.get_body_pos(right_hand.tip_sites[1])
    vertex = np.asarray(trimesh.load_mesh(mesh_path, process=False).vertices[0], dtype=float)
    object_position = tip - vertex + np.array([0.01, 0.0, 0.0])
    hand.set_object_poses(object_position[None], np.array([[0.0, 0.0, 0.0, 1.0]]))
    hand.forward(q)

    source_points = np.repeat((vertex + object_position)[None], 5, axis=0)
    contacts = hand.source_tip_surface_distances(source_points, near_m=0.005, inside_m=0.010)
    assert 1 in contacts
    assert np.isfinite(contacts[1])
    assert not hand.source_tip_surface_distances(source_points + 1.0, near_m=0.005, inside_m=0.010)
    hand.source_tip_surface_distances(source_points, near_m=0.005, inside_m=0.010)
    rows = hand.robot_tip_surface_rows([1], max_visual_gap_m=0.1, max_visual_p95_m=float("inf"))
    assert len(rows) == 1
    assert rows[0][2].shape == (hand.nq,)
    assert np.isfinite(rows[0][1]) and np.isfinite(rows[0][2]).all()
    assert not hand.robot_tip_surface_rows([1], max_visual_gap_m=0.1, max_visual_p95_m=0.006)
    patch_rows = hand.robot_distal_patch_rows({1: tip + np.array([0.002, 0.0, 0.0])})
    assert len(patch_rows) == 1
    assert patch_rows[0][1].shape == (3,)
    assert patch_rows[0][2].shape == (3, hand.nq)
    assert np.isfinite(patch_rows[0][1]).all() and np.isfinite(patch_rows[0][2]).all()


def test_tip_contact_cost_preserves_nonzero_source_gap():
    class DistanceHand:
        def robot_tip_surface_rows(self, indices, *, max_visual_gap_m, max_visual_p95_m):
            assert indices == [2]
            return [(2, 0.015, np.array([1.0, 0.0]))]

    cost = build_tip_contact_cost(
        DistanceHand(),
        {12: 0.008},
        weight=10.0,
        target_distance_m=0.001,
        max_visual_gap_m=0.003,
        max_visual_p95_m=0.006,
        nq=2,
    )
    assert cost is not None
    assert np.allclose(cost.H, np.diag([10.0, 0.0]))
    assert np.allclose(cost.c, [0.07, 0.0])


def test_distal_patch_cost_uses_surface_witness_jacobian():
    class PatchHand:
        def robot_distal_patch_rows(self, targets):
            assert np.allclose(targets[2], [0.1, 0.2, 0.3])
            return [(2, np.array([0.002, -0.003, 0.0]), np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]]))]

    cost = build_contact_patch_cost(PatchHand(), {2: np.array([0.1, 0.2, 0.3])}, weight=1000.0, nq=2)
    assert cost is not None
    assert np.allclose(cost.H, np.diag([1000.0, 4000.0]))
    assert np.allclose(cost.c, [2.0, -6.0])


def test_floating_scene_distance_queries_exclude_visual_mesh(right_hand, pen_dataset):
    fk = FloatingSceneFK(right_hand, [pen_dataset / "assets/pen250/mesh.stl"])
    assert fk.object_geom_ids
    assert all(fk.model.geom_contype[geom] & 2 for geom in fk.object_geom_ids)
    assert all("visual" not in fk.model.geom(geom).name for geom in fk.object_geom_ids)
