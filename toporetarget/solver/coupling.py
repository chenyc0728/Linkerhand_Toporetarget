"""Exact independent-coordinate QP mapping for linear MuJoCo joint equalities."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from toporetarget.solver.qp import (
    ConstraintSet,
    CostTerm,
    QpResult,
    QpSolverOptions,
    QpTask,
    QpTaskLike,
    StepBounds,
    solve_qp_task,
)


@dataclass(frozen=True)
class JointCoupling:
    """Affine full coordinates ``q = lift @ independent + offset``."""

    lift: np.ndarray
    offset: np.ndarray
    independent: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> JointCoupling | None:
        relations: dict[int, tuple[int, float, float]] = {}
        for k in range(model.neq):
            if not model.eq_active0[k] or model.eq_type[k] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            dependent, driver = int(model.eq_obj1id[k]), int(model.eq_obj2id[k])
            if (
                model.jnt_type[dependent] != mujoco.mjtJoint.mjJNT_HINGE
                or model.jnt_type[driver] != mujoco.mjtJoint.mjJNT_HINGE
            ):
                raise ValueError("joint coupling requires scalar hinge joints")
            coeff = model.eq_data[k, :5]
            if not np.allclose(coeff[2:], 0.0, atol=1e-12) or abs(coeff[1]) < 1e-12:
                raise ValueError("only nonzero linear joint mimic relations are supported")
            index = int(model.jnt_qposadr[dependent])
            if index in relations:
                raise ValueError("a joint cannot have two mimic drivers")
            relations[index] = (int(model.jnt_qposadr[driver]), float(coeff[1]), float(coeff[0]))
        if not relations:
            return None

        independent = np.array([i for i in range(model.nq) if i not in relations], dtype=int)
        columns = {int(index): column for column, index in enumerate(independent)}
        lift = np.zeros((model.nq, len(independent)))
        offset = np.zeros(model.nq)
        resolving: set[int] = set()

        def resolve(index: int) -> None:
            if index in columns:
                lift[index, columns[index]] = 1.0
                return
            if index in resolving:
                raise ValueError("cyclic joint mimic relations")
            resolving.add(index)
            driver, ratio, bias = relations[index]
            if driver not in columns and not np.any(lift[driver]):
                resolve(driver)
            lift[index] = ratio * lift[driver]
            offset[index] = ratio * offset[driver] + bias
            resolving.remove(index)

        for index in range(model.nq):
            if not np.any(lift[index]):
                resolve(index)
        return cls(lift=lift, offset=offset, independent=independent)

    def repeated(self, count: int) -> JointCoupling:
        """Block-diagonal coordinates for a window of ``count`` frames."""
        n, k = self.lift.shape
        return JointCoupling(
            lift=np.kron(np.eye(count), self.lift),
            offset=np.tile(self.offset, count),
            independent=np.concatenate([self.independent + frame * n for frame in range(count)]),
        )

    def project(self, q: np.ndarray) -> np.ndarray:
        """Place passive joints exactly on their drivers' affine manifold."""
        values = np.asarray(q, dtype=float)
        return self.lift @ values[self.independent] + self.offset

    def reduce_task(self, task: QpTaskLike) -> QpTask:
        """Minimize the original quadratic in independent step coordinates.

        Every full-coordinate step bound is intersected into its driver's bound.
        This keeps mimic limits hard even when penetration constraints use slack.
        """
        T = self.lift
        lb = np.full(T.shape[1], -np.inf)
        ub = np.full(T.shape[1], np.inf)
        for row in range(T.shape[0]):
            columns = np.flatnonzero(T[row])
            if len(columns) != 1:
                raise ValueError("each coupled joint must depend on one independent coordinate")
            column = int(columns[0])
            ratio = T[row, column]
            a, b = task.lb[row] / ratio, task.ub[row] / ratio
            lb[column] = max(lb[column], min(a, b))
            ub[column] = min(ub[column], max(a, b))
        if np.any(lb > ub + 1e-10):
            raise ValueError("joint mimic step bounds are infeasible")
        G = None if task.G is None else task.G @ T
        constraints = ConstraintSet.none() if G is None else ConstraintSet.from_rows(G=G, h=task.h)
        return QpTask(
            cost=CostTerm(H=T.T @ task.H @ T, c=T.T @ task.c),
            bounds=StepBounds(lb=lb, ub=ub),
            constraints=constraints,
        )

    def solve_task(self, task: QpTaskLike, options: QpSolverOptions) -> QpResult:
        result = solve_qp_task(self.reduce_task(task), options)
        return QpResult(dq=self.lift @ result.dq, n_shrinks=result.n_shrinks, found=result.found)
