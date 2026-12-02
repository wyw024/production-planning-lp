"""单纯形表法（负责人：成员 A）。

问题：max c^T x  s.t.  A x <= b, x >= 0, 且 b >= 0（松弛变量构成初始基）。
单纯形表布局：前 m 行为约束行 [A | I | b]，最后一行为目标行 [-c | 0 | 0]。
"""
import time

import numpy as np

from pivot_rules import RULES, choose_entering_variable


def solve_lp(c, A, b, pivot_rule="largest", seed=None, tol=1e-9, max_iter=100000):
    """求解 LP，返回 dict:
        status     : "optimal" | "unbounded" | "iteration_limit"
        objective  : float 或 None（unbounded）
        x          : 长度 n 的 ndarray 或 None
        dual       : 长度 m 的 ndarray 或 None（对偶最优解 y，见下方说明）
        iterations : 实际完成的换基（pivot）次数
        runtime    : 秒
    对偶解：最优时目标行中松弛变量列的值即为 y（影子价格）。
    """
    if pivot_rule not in RULES:
        raise ValueError(f"unknown pivot rule: {pivot_rule!r}")
    t0 = time.perf_counter()
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = A.shape
    rng = np.random.default_rng(seed)

    T = np.zeros((m + 1, n + m + 1))
    T[:m, :n] = A
    T[:m, n:n + m] = np.eye(m)
    T[:m, -1] = b
    T[m, :n] = -c
    basis = list(range(n, n + m))

    iters = 0
    status = "optimal"
    while True:
        obj_row = T[m, :-1]
        eligible = np.flatnonzero(obj_row < -tol)
        if eligible.size == 0:
            break  # 最优
        if iters >= max_iter:
            status = "iteration_limit"
            break
        j = choose_entering_variable(obj_row, eligible, pivot_rule, rng)

        col = T[:m, j]
        pos = col > tol
        if not pos.any():
            status = "unbounded"
            break
        ratios = np.full(m, np.inf)
        ratios[pos] = T[:m, -1][pos] / col[pos]
        rmin = ratios.min()
        ties = np.flatnonzero(ratios <= rmin + tol)
        r = int(ties[np.argmin([basis[i] for i in ties])])  # 并列取基变量下标最小

        # 主元变换
        T[r] /= T[r, j]
        factor = T[:, j].copy()
        factor[r] = 0.0
        T -= np.outer(factor, T[r])
        basis[r] = j
        iters += 1

    runtime = time.perf_counter() - t0
    if status == "unbounded":
        return {"status": status, "objective": None, "x": None, "dual": None,
                "iterations": iters, "runtime": runtime}
    full = np.zeros(n + m)
    full[basis] = T[:m, -1]
    return {"status": status, "objective": float(T[m, -1]), "x": full[:n].copy(),
            "dual": T[m, n:n + m].copy(), "iterations": iters, "runtime": runtime}
