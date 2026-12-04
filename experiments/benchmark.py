"""统一实验脚本（负责人：成员 D）。

python experiments/benchmark.py --input data/worst_case --reps 30 --out results/worst_case.csv
python experiments/benchmark.py --input data/sparse_500 --reps 30 --out results/sparse_500.csv
python experiments/benchmark.py --input data/sparse_1000 --reps 5 --skip-memory --out results/sparse_1000.csv

largest 为确定性，只跑 1 次；random 跑 reps 次（seed = 0..reps-1），逐次记录。
计时和内存测量分开：先在未开启 tracemalloc 的情况下计时，再用相同 seed
单独运行一次测内存，避免内存跟踪开销污染 runtime_s。
peak_mem_mb 仅表示 tracemalloc 跟踪到的 Python 内存峰值，不等于整个进程的 RSS。
"""
import argparse
import csv
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import collect_instances, load_instance  # noqa: E402
from simplex import solve_lp  # noqa: E402

FIELDS = ["instance", "m", "n", "rule", "run_id", "seed", "status", "objective",
          "iterations", "runtime_s", "peak_mem_mb"]


def warm_up():
    """正式测量前初始化求解器和内存跟踪，预热运行不写入结果。"""
    c = [12.0, 15.0]
    A = [[0.25, 0.5], [0.5, 0.5], [0.25, 0.0]]
    b = [120.0, 150.0, 50.0]
    for rule in ("largest", "random"):
        solve_lp(c, A, b, pivot_rule=rule, seed=0)
    tracemalloc.start()
    solve_lp(c, A, b, pivot_rule="largest")
    tracemalloc.stop()


def run_one(c, A, b, rule, seed, measure_memory=True):
    # 第一次运行只用于计时，不开内存跟踪。
    r = solve_lp(c, A, b, pivot_rule=rule, seed=seed)
    if not measure_memory:
        return r, None

    # 第二次使用相同 seed，随机路径相同；只采用这次运行的内存数据。
    tracemalloc.start()
    try:
        solve_lp(c, A, b, pivot_rule=rule, seed=seed)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return r, peak / 1e6


def benchmark(input_path, reps, out_csv, measure_memory=True):
    if reps < 1:
        raise ValueError("reps must be at least 1")
    warm_up()
    rows = []
    for f in collect_instances(input_path):
        c, A, b = load_instance(f)
        m, n = A.shape
        plan = [("largest", None, 0)] + [("random", s, s) for s in range(reps)]
        for rule, seed, run_id in plan:
            r, mem = run_one(c, A, b, rule, seed, measure_memory)
            rows.append({"instance": f.stem, "m": m, "n": n, "rule": rule,
                         "run_id": run_id, "seed": "" if seed is None else seed,
                         "status": r["status"],
                         "objective": "" if r["objective"] is None else r["objective"],
                         "iterations": r["iterations"], "runtime_s": r["runtime"],
                         "peak_mem_mb": "" if mem is None else mem})
        print(f"{f.stem}: done", flush=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default="results/benchmark.csv")
    ap.add_argument("--skip-memory", action="store_true",
                    help="跳过第二次内存测量，节省大规模实验时间；内存列留空")
    a = ap.parse_args()
    benchmark(a.input, a.reps, a.out, measure_memory=not a.skip_memory)
