"""基础正确性测试（负责人：成员 C）。"""
from pathlib import Path

import numpy as np
import pytest

from data_loader import collect_instances, load_instance
from pivot_rules import choose_entering_variable
from simplex import solve_lp
from tests.validate import check_dual, verify

DATA = Path(__file__).resolve().parent.parent / "data"

EX1 = (np.array([12.0, 15.0]),
       np.array([[0.25, 0.5], [0.5, 0.5], [0.25, 0.0]]),
       np.array([120.0, 150.0, 50.0]))


def test_example1_largest():
    r = solve_lp(*EX1, pivot_rule="largest")  
    assert r["status"] == "optimal"
    assert r["objective"] == pytest.approx(4140.0)
    assert r["x"] == pytest.approx([120.0, 180.0])
    assert r["iterations"] == 2          # 题目：先换入 x2 共 2 次


def test_example1_random_is_correct():
    for seed in range(20):
        r = solve_lp(*EX1, pivot_rule="random", seed=seed)  
        assert r["objective"] == pytest.approx(4140.0)
        assert r["iterations"] in (2, 3)  # 先换入 x1 则 3 次


def test_example1_dual():
    r = solve_lp(*EX1)
    assert check_dual(*EX1, r)
    assert r["dual"] == pytest.approx([12.0, 18.0, 0.0])


def test_choose_entering_rules():
    rc = np.array([-1.0, -5.0, 0.0, -3.0])
    el = np.array([0, 1, 3])
    assert choose_entering_variable(rc, el, "largest") == 1
    rng = np.random.default_rng(0)
    assert choose_entering_variable(rc, el, "random", rng) in (0, 1, 3)
    with pytest.raises(ValueError):
        choose_entering_variable(rc, np.array([], dtype=int))


@pytest.mark.parametrize("rule", ["largest", "random"])
def test_random_instances_vs_scipy(rule):
    rng = np.random.default_rng(42)
    for _ in range(30):
        m, n = rng.integers(3, 9, size=2)
        A = rng.uniform(0.1, 5, (m, n))      # 正矩阵 => 有界
        b = rng.uniform(1, 50, m)
        c = rng.uniform(1, 10, n)
        verify(c, A, b, solve_lp(c, A, b, pivot_rule=rule, seed=1))


@pytest.mark.skipif(not DATA.exists(), reason="data/ 不存在")
@pytest.mark.parametrize("rule", ["largest", "random"])
def test_all_small_instances_vs_scipy(rule):
    files = collect_instances(DATA / "small") if (DATA / "small").exists() else []
    if (DATA / "example1.dat").exists():
        files.append(DATA / "example1.dat")
    seeds = [0] if rule == "largest" else range(5)   # random 多 seed
    for f in files:
        c, A, b = load_instance(f)
        for seed in seeds:
            verify(c, A, b, solve_lp(c, A, b, pivot_rule=rule, seed=seed))


@pytest.mark.skipif(not DATA.exists(), reason="data/ 不存在")
def test_small_instances_dual():
    files = collect_instances(DATA / "small") if (DATA / "small").exists() else []
    if (DATA / "example1.dat").exists():
        files.append(DATA / "example1.dat")
    for f in files:
        c, A, b = load_instance(f)
        r = solve_lp(c, A, b)
        assert r["status"] == "optimal"
        assert check_dual(c, A, b, r)


@pytest.mark.skipif(not (DATA / "sparse_100").exists(), reason="data/sparse_100 不存在")
@pytest.mark.parametrize("rule", ["largest", "random"])
def test_sparse100_instances_vs_scipy_and_dual(rule):
    seeds = [0] if rule == "largest" else [0, 1, 2]
    for f in collect_instances(DATA / "sparse_100"):
        c, A, b = load_instance(f)
        for seed in seeds:
            r = solve_lp(c, A, b, pivot_rule=rule, seed=seed)
            verify(c, A, b, r)
            check_dual(c, A, b, r)


def test_choose_entering_tie_breaks_smallest_index():
    rc = np.array([-4.0, -4.0, -4.0])
    assert choose_entering_variable(rc, np.array([1, 2]), "largest") == 1
    # assert choose_entering_variable(rc, np.array([2, 1]), "largest") == 2
    assert choose_entering_variable(rc, np.array([2, 1]), "largest") == 1


def test_invalid_pivot_rule_raises():
    with pytest.raises(ValueError):
        solve_lp(*EX1, pivot_rule="does-not-exist")


def test_random_seed_reproducible():
    r1 = solve_lp(*EX1, pivot_rule="random", seed=7)
    r2 = solve_lp(*EX1, pivot_rule="random", seed=7)
    assert r1["iterations"] == r2["iterations"]
    assert r1["x"] == pytest.approx(r2["x"])


def test_max_iter_reports_iteration_limit():
    r = solve_lp(*EX1, max_iter=0)
    assert r["status"] == "iteration_limit"
    assert r["iterations"] == 0

# ---- B 的并列规则（largest：|检验数| 相同则取下标最小者）----------------------

@pytest.mark.parametrize("eligible", [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]])
def test_largest_tie_independent_of_eligible_order(eligible):
    # 下标 1、2 并列最大（|-5|），不论 eligible 怎么排，都应选 1
    rc = np.array([-1.0, -5.0, -5.0, -3.0])
    assert choose_entering_variable(rc, np.array(eligible), "largest") == 1


def test_largest_picks_max_magnitude_without_tie():
    rc = np.array([-1.0, -2.0, -9.0, -3.0])
    assert choose_entering_variable(rc, np.array([3, 2, 0, 1]), "largest") == 2


def test_largest_ignores_non_eligible_columns():
    # 下标 0 的 |值| 最大但不在 eligible 中，不能被选
    rc = np.array([-9.0, -2.0, -2.0])
    assert choose_entering_variable(rc, np.array([2, 1]), "largest") == 1


def test_random_rule_stays_within_eligible_and_reproducible():
    rc = np.array([-1.0, -5.0, -5.0, -3.0])
    el = np.array([1, 2, 3])
    a = [choose_entering_variable(rc, el, "random", np.random.default_rng(7)) for _ in range(5)]
    assert set(a) <= {1, 2, 3} and len(set(a)) == 1   # 同一种子结果相同


@pytest.mark.skipif(not (DATA / "worst_case").exists(), reason="data/worst_case 不存在")
@pytest.mark.parametrize("n", [4, 6, 8, 10])
def test_worst_case_largest_takes_2n_minus_1_pivots(n):
    # B 在 docs/algorithm.md 证明：largest 在 worst_case 上恰好 2^n - 1 次换基
    c, A, b = load_instance(DATA / "worst_case" / f"wc_n{n:02d}.dat")
    r = solve_lp(c, A, b, pivot_rule="largest")
    assert r["status"] == "optimal"
    assert r["iterations"] == 2 ** n - 1