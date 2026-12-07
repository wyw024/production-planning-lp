"""对偶解检验（拓展项）：强对偶 bᵀy = cᵀx，对偶可行 Aᵀy ≥ c、y ≥ 0。"""
from pathlib import Path

import numpy as np
import pytest

from data_loader import collect_instances, load_instance
from simplex import solve_lp

DATA = Path(__file__).resolve().parent.parent / "data"


def _check_dual(c, A, b, rule="largest", seed=0):
    r = solve_lp(c, A, b, pivot_rule=rule, seed=seed)
    if r["status"] != "optimal":
        assert r["dual"] is None
        return
    y, x = r["dual"], r["x"]
    scale = max(1.0, abs(r["objective"]))
    assert abs(b @ y - c @ x) / scale < 1e-9          # 强对偶
    assert np.all(y >= -1e-9)                         # y >= 0
    assert np.all(A.T @ y >= c - 1e-9 * (1 + np.abs(c)))  # 对偶可行


@pytest.mark.parametrize("rule", ["largest", "random"])
def test_dual_random_instances(rule):
    rng = np.random.default_rng(3)
    for _ in range(30):
        m, n = rng.integers(3, 12, size=2)
        A = rng.uniform(0.1, 5, (m, n)) * (rng.random((m, n)) < 0.6)
        A[:, 0] += 0.5
        _check_dual(rng.uniform(1, 10, n), A, rng.uniform(1, 50, m), rule)


@pytest.mark.skipif(not DATA.exists(), reason="data/ 不存在")
@pytest.mark.parametrize("sub", ["small", "edge_cases", "worst_case", "sparse_100"])
def test_dual_on_dataset(sub):
    files = collect_instances(DATA / sub)
    assert files, f"data/{sub} 为空"
    for f in files:
        _check_dual(*load_instance(f))


def test_dual_example1_values():
    ex = DATA / "example1.dat"
    if not ex.exists():
        pytest.skip("example1.dat 不存在")
    c, A, b = load_instance(ex)
    r = solve_lp(c, A, b)
    assert r["dual"] == pytest.approx([12.0, 18.0, 0.0])
