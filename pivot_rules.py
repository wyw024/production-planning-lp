"""换入变量选择策略（负责人：成员 B）。

约定（与 simplex.py 一致）：
    reduced_costs = 单纯形表目标行（z_j - c_j），值 < 0 表示增大该变量可改善目标；
    eligible      = 目标行 < -tol 的非基变量下标（numpy 整型数组，非空）。
"""
import numpy as np

RULES = ("largest", "random")


def choose_entering_variable(reduced_costs, eligible, rule="largest", rng=None):
    """返回被选中的换入变量下标（全局列号，0 起）。

    largest: 在 eligible 中选检验数绝对值最大者（并列取下标最小者）
    random : 在 eligible 中均匀随机选一个（由 rng 控制种子）
    """
    eligible = np.asarray(eligible)
    if eligible.size == 0:
        raise ValueError("eligible must be non-empty")
    if rule == "largest":
        magnitudes = np.abs(np.asarray(reduced_costs)[eligible])
        tied_columns = eligible[magnitudes == magnitudes.max()]
        return int(tied_columns.min())
    if rule == "random":
        if rng is None:
            rng = np.random.default_rng()
        return int(rng.choice(eligible))
    raise ValueError(f"unknown pivot rule: {rule!r}, expected one of {RULES}")
