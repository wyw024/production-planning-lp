"""逐步记录换基过程，解释 largest 与 random 的换基次数差异。

复刻 simplex.solve_lp 的主循环（同样的建表、比值检验、并列规则），额外记录每一步：
    n_eligible : 候选换入变量个数
    rc         : 被选中变量的 |检验数|（该变量每增加 1 单位，目标函数的增长率）
    step       : 换入变量取值（最小比值），即沿该方向走了多远
    gain       : 本步目标函数增量 = rc * step
并检查迭代次数、最优值与 solve_lp 完全一致。

python experiments/analyze_pivots.py --input data/sparse_500 --seeds 10 --out results/pivot_analysis.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import collect_instances, load_instance  # noqa: E402
from pivot_rules import choose_entering_variable  # noqa: E402
from simplex import solve_lp  # noqa: E402


def trace(c, A, b, rule, seed=None, tol=1e-9):
    m, n = A.shape
    rng = np.random.default_rng(seed)
    T = np.zeros((m + 1, n + m + 1))
    T[:m, :n], T[:m, n:n + m], T[:m, -1], T[m, :n] = A, np.eye(m), b, -c
    basis = list(range(n, n + m))
    log = []
    while True:
        obj = T[m, :-1]
        el = np.flatnonzero(obj < -tol)
        if el.size == 0:
            break
        j = choose_entering_variable(obj, el, rule, rng)
        col = T[:m, j]
        pos = col > tol
        ratios = np.full(m, np.inf)
        ratios[pos] = T[:m, -1][pos] / col[pos]
        rmin = ratios.min()
        ties = np.flatnonzero(ratios <= rmin + tol)
        r = int(ties[np.argmin([basis[i] for i in ties])])
        rc = -obj[j]
        log.append((el.size, rc, rmin, rc * rmin))
        T[r] /= T[r, j]
        f = T[:, j].copy()
        f[r] = 0.0
        T -= np.outer(f, T[r])
        basis[r] = j
    return np.array(log), float(T[m, -1])


def summarize(log):
    k = len(log)
    return {
        "pivots": k,
        "eligible_mean": log[:, 0].mean(),
        "eligible_first": log[0, 0],
        "rc_mean": log[:, 1].mean(),
        "step_mean": log[:, 2].mean(),
        "gain_mean": log[:, 3].mean(),
        "degenerate_frac": float((log[:, 2] < 1e-12).mean()),
        "first10_gain_share": float(log[:10, 3].sum() / log[:, 3].sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/sparse_500")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="results/pivot_analysis.csv")
    a = ap.parse_args()
    rows = []
    for f in collect_instances(a.input):
        c, A, b = load_instance(f)
        for rule, seeds in (("largest", [None]), ("random", range(a.seeds))):
            for s in seeds:
                log, obj = trace(c, A, b, rule, s)
                ref = solve_lp(c, A, b, pivot_rule=rule, seed=s)
                assert len(log) == ref["iterations"], "与 solve_lp 换基次数不一致"
                assert abs(obj - ref["objective"]) <= 1e-9 * max(1, abs(obj))
                rows.append({"instance": f.stem, "rule": rule,
                             "seed": "" if s is None else s, **summarize(log)})
        print(f.stem, "done", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    g = df.groupby(["instance", "rule"]).mean(numeric_only=True).drop(columns="seed", errors="ignore")
    pd.set_option("display.width", 200)
    print(g.round(4).to_string())
