"""统一实验脚本（负责人：成员 D）。

python experiments/benchmark.py --input data/worst_case --reps 30 --out results/worst_case.csv
python experiments/benchmark.py --input data/sparse_500 --reps 30 --out results/sparse_500.csv

largest 为确定性，只跑 1 次；random 跑 reps 次（seed = 0..reps-1），逐次记录。
CSV 列：instance,m,n,rule,seed,status,objective,iterations,runtime_s,peak_mem_mb
"""
import argparse
import csv
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import collect_instances, load_instance  # noqa: E402
from simplex import solve_lp  # noqa: E402

FIELDS = ["instance", "m", "n", "rule", "seed", "status", "objective",
          "iterations", "runtime_s", "peak_mem_mb"]


def run_one(c, A, b, rule, seed):
    tracemalloc.start()
    r = solve_lp(c, A, b, pivot_rule=rule, seed=seed)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return r, peak / 1e6


def benchmark(input_path, reps, out_csv):
    rows = []
    for f in collect_instances(input_path):
        c, A, b = load_instance(f)
        m, n = A.shape
        plan = [("largest", None)] + [("random", s) for s in range(reps)]
        for rule, seed in plan:
            r, mem = run_one(c, A, b, rule, seed)
            rows.append({"instance": f.stem, "m": m, "n": n, "rule": rule,
                         "seed": "" if seed is None else seed, "status": r["status"],
                         "objective": "" if r["objective"] is None else r["objective"],
                         "iterations": r["iterations"], "runtime_s": r["runtime"],
                         "peak_mem_mb": mem})
        print(f"{f.stem}: done", flush=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default="results/benchmark.csv")
    a = ap.parse_args()
    benchmark(a.input, a.reps, a.out)
