"""边界情况测试（负责人：成员 C）：无界、退化、多重最优、输出格式。"""
from pathlib import Path

import numpy as np
import pytest

from data_loader import collect_instances, load_instance
from result_writer import fmt, write_dual, write_results, write_solution
from simplex import solve_lp
from tests.validate import check_dual, check_feasible, verify

DATA = Path(__file__).resolve().parent.parent / "data"


def test_unbounded():
    # max x1 + x2  s.t.  x1 - x2 <= 1  -> x2 可无限增大
    c = np.array([1.0, 1.0])
    A = np.array([[1.0, -1.0]])
    b = np.array([1.0])
    r = solve_lp(c, A, b)
    assert r["status"] == "unbounded"
    assert r["objective"] is None and r["x"] is None and r["dual"] is None


def test_zero_objective():
    r = solve_lp(np.zeros(2), np.eye(2), np.ones(2))
    assert r["status"] == "optimal" and r["objective"] == 0 and r["iterations"] == 0


def test_degenerate_rhs_zero():
    # b 含 0（退化），不要求防循环，但应得到正确最优值
    c = np.array([3.0, 2.0])
    A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    b = np.array([4.0, 0.0, 3.0])
    verify(c, A, b, solve_lp(c, A, b))


def test_multiple_optima():
    # 目标与第一条约束平行 -> 多重最优，只需任一最优解
    c = np.array([1.0, 1.0])
    A = np.array([[1.0, 1.0]])
    b = np.array([5.0])
    r = solve_lp(c, A, b)
    assert r["objective"] == pytest.approx(5.0)
    assert check_feasible(A, b, r["x"])


@pytest.mark.skipif(not (DATA / "edge_cases").exists(), reason="data/edge_cases 不存在")
@pytest.mark.parametrize("rule", ["largest", "random"])
def test_edge_case_files_vs_scipy(rule):
    seeds = [0] if rule == "largest" else range(5)   # random 多 seed
    for f in collect_instances(DATA / "edge_cases"):
        c, A, b = load_instance(f)
        for seed in seeds:
            verify(c, A, b, solve_lp(c, A, b, pivot_rule=rule, seed=seed, max_iter=10000))


@pytest.mark.skipif(not (DATA / "edge_cases").exists(), reason="data/edge_cases 不存在")
@pytest.mark.parametrize("rule", ["largest", "random"])
def test_edge_case_files_dual(rule):
    for f in collect_instances(DATA / "edge_cases"):
        c, A, b = load_instance(f)
        r = solve_lp(c, A, b, pivot_rule=rule, seed=0, max_iter=10000)
        assert check_dual(c, A, b, r)


def test_output_format(tmp_path):
    write_results(tmp_path / "r.tsv", [("a", "optimal", 4140.0), ("b", "unbounded", None)])
    write_solution(tmp_path / "s.tsv", [("a", np.array([120.0, 0.0, 180.0])), ("b", None)])
    assert (tmp_path / "r.tsv").read_text().splitlines() == [
        "instance_id\tstatus\tobjective", "a\toptimal\t4140", "b\tunbounded\t"]
    assert (tmp_path / "s.tsv").read_text().splitlines() == [
        "instance_id\tvar\tvalue", "a\t1\t120", "a\t3\t180"]


def test_dual_output_format(tmp_path):
    write_dual(tmp_path / "d.tsv", [("a", np.array([0.0, 2.5, 0.0])), ("b", None)])
    assert (tmp_path / "d.tsv").read_text().splitlines() == [
        "instance_id\trow\tvalue", "a\t2\t2.5"]


def test_output_precision_at_least_8_significant_digits():
    for v in (1.23456789012345, 4140.0001234567, 1.0 / 3.0):
        assert abs(float(fmt(v)) - v) / max(1.0, abs(v)) < 1e-8


def test_output_zero_tolerance_filtering(tmp_path):
    vals = np.array([0.0, 1e-13, -1e-12, 1e-11, -2e-11])
    write_solution(tmp_path / "s.tsv", [("inst", vals)])
    write_dual(tmp_path / "d.tsv", [("inst", vals)])
    assert (tmp_path / "s.tsv").read_text().splitlines() == [
        "instance_id\tvar\tvalue", "inst\t4\t1e-11", "inst\t5\t-2e-11"]
    assert (tmp_path / "d.tsv").read_text().splitlines() == [
        "instance_id\trow\tvalue", "inst\t4\t1e-11", "inst\t5\t-2e-11"]
