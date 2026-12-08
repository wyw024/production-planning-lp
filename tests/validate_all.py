"""对 data/ 下所有实例用 SciPy(HiGHS) 交叉核对（负责人：成员 C）。

python tests/validate_all.py                       # 全部实例
python tests/validate_all.py --skip sparse_1000    # 跳过大实例（约 1~2 分钟）
输出 results/validation_report.csv，并打印汇总；任一实例不通过则退出码为 1。

核对项（每个实例、每种规则 largest / random(seed=0)）：
  status    : 与 SciPy 的 optimal / unbounded 一致
  obj_relerr: |obj - ref| / max(1, |ref|)，要求 < 1e-6（题目验收标准）
  x_min     : min(x)，要求 >= -1e-9（非负）
  viol      : max(Ax - b, 0) 的最大值，要求 <= 1e-6 * (1+|b|)
  cx_gap    : |c·x - obj| / max(1,|obj|)，x 与报告的目标值自洽
  dual_gap  : |b·y - obj| / max(1,|obj|)，强对偶
  dual_viol : max(c - Aᵀy, 0) 的最大值与 min(y)，对偶可行性
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_loader import collect_instances, load_instance  # noqa: E402
from simplex import solve_lp  # noqa: E402

FIELDS = ["group", "instance", "m", "n", "rule", "status", "ref_status", "objective",
          "ref_objective", "obj_relerr", "x_min", "viol", "cx_gap", "dual_gap",
          "dual_viol", "pivots", "passed"]


def reference(c, A, b):
    r = linprog(-c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
    if r.status == 0:
        return "optimal", -r.fun
    if r.status == 3:
        return "unbounded", None
    raise RuntimeError(f"SciPy status {r.status}: {r.message}")


def check(c, A, b, rule, ref_status, ref_obj):
    r = solve_lp(c, A, b, pivot_rule=rule, seed=0)
    row = {"rule": rule, "status": r["status"], "ref_status": ref_status,
           "pivots": r["iterations"], "objective": r["objective"], "ref_objective": ref_obj}
    ok = r["status"] == ref_status
    if ref_status == "optimal" and ok:
        x, y, obj = r["x"], r["dual"], r["objective"]
        row["obj_relerr"] = abs(obj - ref_obj) / max(1.0, abs(ref_obj))
        row["x_min"] = float(x.min())
        row["viol"] = float(np.max(np.maximum(A @ x - b, 0) / (1 + np.abs(b))))
        row["cx_gap"] = abs(float(c @ x) - obj) / max(1.0, abs(obj))
        row["dual_gap"] = abs(float(b @ y) - obj) / max(1.0, abs(obj))
        row["dual_viol"] = float(max(np.max(np.maximum(c - A.T @ y, 0)), np.max(np.maximum(-y, 0))))
        ok = (row["obj_relerr"] < 1e-6 and row["x_min"] >= -1e-9 and row["viol"] <= 1e-6
              and row["cx_gap"] < 1e-6 and row["dual_gap"] < 1e-6 and row["dual_viol"] <= 1e-6)
    row["passed"] = bool(ok)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--skip", nargs="*", default=[], help="跳过的子目录名")
    ap.add_argument("--out", default=str(ROOT / "results" / "validation_report.csv"))
    a = ap.parse_args()
    rows = []
    for f in collect_instances(a.data):
        group = f.parent.name if f.parent.name != Path(a.data).name else "root"
        if group in a.skip:
            continue
        c, A, b = load_instance(f)
        ref_status, ref_obj = reference(c, A, b)
        for rule in ("largest", "random"):
            row = check(c, A, b, rule, ref_status, ref_obj)
            row.update(group=group, instance=f.stem, m=A.shape[0], n=A.shape[1])
            rows.append(row)
        print(f"{group}/{f.stem}: ref={ref_status}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    bad = [r for r in rows if not r["passed"]]
    opt = [r for r in rows if r["ref_status"] == "optimal"]
    print(f"\n实例×规则 共 {len(rows)} 组，通过 {len(rows) - len(bad)}，失败 {len(bad)}")
    if opt:
        for k in ("obj_relerr", "viol", "dual_gap", "dual_viol"):
            print(f"  max {k:<10} = {max(r[k] for r in opt):.3e}")
        print(f"  min x_min      = {min(r['x_min'] for r in opt):.3e}")
    for r in bad:
        print("  FAIL:", r["group"], r["instance"], r["rule"], r["status"], r["ref_status"])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
