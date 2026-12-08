"""结果验证工具（负责人：成员 C）。SciPy 仅用于核对，不参与求解。"""
import numpy as np


def check_feasible(A, b, x, tol=1e-6):
    """x >= 0 且 Ax <= b（带相对容差）。"""
    x = np.asarray(x)
    return bool(np.all(x >= -tol) and np.all(A @ x <= b + tol * (1 + np.abs(b))))


def rel_err(a, b):
    return abs(a - b) / max(1.0, abs(b))


def scipy_reference(c, A, b):
    """返回 (status, objective)；status 为 optimal / unbounded。"""
    from scipy.optimize import linprog
    r = linprog(-np.asarray(c), A_ub=A, b_ub=b, bounds=(0, None), method="highs")
    if r.status == 0:
        return "optimal", -r.fun
    if r.status == 3:
        return "unbounded", None
    raise RuntimeError(f"scipy status {r.status}: {r.message}")


def verify(c, A, b, result, tol=1e-6):
    """对 solve_lp 的返回值做完整核对，通过返回 True，否则抛 AssertionError。"""
    ref_status, ref_obj = scipy_reference(c, A, b)
    assert result["status"] == ref_status, (result["status"], ref_status)
    if ref_status == "optimal":
        assert rel_err(result["objective"], ref_obj) < tol
        assert check_feasible(A, b, result["x"])
        assert rel_err(float(np.dot(c, result["x"])), ref_obj) < tol
    return True


def check_dual(c, A, b, result, tol=1e-6):
    """校验对偶解：强对偶、对偶非负、对偶可行及互补松弛条件。"""
    if result["status"] != "optimal":
        assert result["dual"] is None
        return True
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    x = np.asarray(result["x"], dtype=float)
    y = np.asarray(result["dual"], dtype=float)

    dual_obj = float(b @ y)
    primal_obj = float(c @ x)
    assert rel_err(dual_obj, primal_obj) < tol
    assert rel_err(dual_obj, float(result["objective"])) < tol
    assert np.all(y >= -tol)
    assert np.all(A.T @ y >= c - tol * (1.0 + np.abs(c)))

    # 互补松弛：y_i * (b_i - (Ax)_i) = 0, x_j * ((A^T y)_j - c_j) = 0
    primal_slack = b - A @ x
    dual_slack = A.T @ y - c
    assert np.all(np.abs(y * primal_slack) <= tol * (1.0 + np.abs(b) * np.abs(y)))
    assert np.all(np.abs(x * dual_slack) <= tol * (1.0 + np.abs(c) * np.abs(x)))
    return True
