"""Linear DIP mimic relations remain exact throughout L20 retargeting."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from toporetarget.config import load_config
from toporetarget.solver.coupling import JointCoupling
from toporetarget.solver.hand import HandSpec
from toporetarget.solver.qp import CostTerm, QpSolverOptions, QpTask, StepBounds
from toporetarget.solver.run import build_hand_config
from toporetarget.solver.selfcol import optimize_trajectory
from toporetarget.solver.session import FrameSolver
from toporetarget.solver.settings import SelfColConfig


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "toporetarget/robots/linkerhand_l20_left.json"


@pytest.fixture(scope="module")
def l20_hand():
    if not (ROOT / "linkerhand_l20/left/meshes/collisions/thumb_distal.STL").exists():
        pytest.skip("local L20 mesh assets are not present")
    return HandSpec.from_config(load_config(CONFIG))


def test_reduced_qp_keeps_mimic_and_passive_bounds_hard(l20_hand):
    model = mujoco.MjModel.from_xml_path(str(l20_hand.hand_xml))
    coupling = JointCoupling.from_model(model)
    assert coupling is not None and coupling.lift.shape == (21, 16)
    pip = model.joint("index_pip").qposadr[0]
    dip = model.joint("index_dip").qposadr[0]
    desired = np.zeros(model.nq)
    desired[dip] = 1.0
    lower = np.full(model.nq, -0.1)
    upper = np.full(model.nq, 0.1)
    upper[dip] = 0.02
    task = QpTask(
        cost=CostTerm(H=np.eye(model.nq), c=-desired),
        bounds=StepBounds(lb=lower, ub=upper),
    )
    options = QpSolverOptions(0, True, 0.001, 0.03, 1e5)
    result = coupling.solve_task(task, options)
    assert result.found
    assert abs(result.dq[dip] - 0.8917 * result.dq[pip]) < 1e-10
    assert result.dq[dip] <= 0.02 + 1e-9
    assert result.dq[pip] > 0


def test_frame_solver_and_selfcol_keep_all_five_relations(l20_hand):
    config = build_hand_config(load_config(CONFIG))
    config.penetration.enabled_warmup = False
    config.penetration.enabled_s2 = False
    config.tip_contact.enabled = False
    session = FrameSolver.from_paths(config, l20_hand)
    hand_model = session.retargeter.runtime.hand
    coupling = JointCoupling.from_model(hand_model.model)
    assert coupling is not None and coupling.lift.shape == (27, 22)
    target = hand_model.get_default_qpos()
    target[6 + 1] = 0.3
    target[6 + 3] = 0.3
    target[6 + 6] = 0.5
    target[6 + 7] = 0.4
    target = coupling.project(target)
    hand_model.forward(target)
    landmarks = np.zeros((21, 3))
    for index, name in l20_hand.keypoint_targets().items():
        landmarks[index] = hand_model.get_body_pos(name)

    for _ in range(2):
        q = session.step_palm(landmarks, np.empty((0, 3)), np.empty((0, 4)))
        assert np.max(np.abs(q - coupling.project(q))) < 1e-10
        assert np.max(np.abs(q[6:])) > 0.01

    finger_model = mujoco.MjModel.from_xml_path(str(l20_hand.hand_xml))
    finger_coupling = JointCoupling.from_model(finger_model)
    assert finger_coupling is not None
    q_ref = np.repeat(q[None, 6:], 4, axis=0)
    q_ref[:, finger_model.joint("index_dip").qposadr[0]] += 0.1
    cleaned, _ = optimize_trajectory(
        q_ref, hand=l20_hand, config=SelfColConfig(max_iters=2, max_window=4, overlap=1)
    )
    expected = cleaned[:, finger_coupling.independent] @ finger_coupling.lift.T + finger_coupling.offset
    assert np.max(np.abs(cleaned - expected)) < 1e-10
