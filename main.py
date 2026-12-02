"""命令行入口（负责人：成员 A）。

python main.py lp --input data/example1.dat --rule largest --out results.tsv --solution solution.tsv
python main.py lp --input data/sparse_100 --rule random --seed 0 --dual dual.tsv
"""
import argparse
import sys

from data_loader import collect_instances, load_instance
from result_writer import write_dual, write_results, write_solution
from simplex import solve_lp


def run_lp(args):
    files = collect_instances(args.input)
    if not files:
        sys.exit(f"no .dat files found under {args.input}")
    res_rows, sol_rows, dual_rows = [], [], []
    for f in files:
        c, A, b = load_instance(f)
        r = solve_lp(c, A, b, pivot_rule=args.rule, seed=args.seed)
        iid = f.stem
        res_rows.append((iid, r["status"], r["objective"]))
        sol_rows.append((iid, r["x"]))
        dual_rows.append((iid, r["dual"]))
        print(f"{iid}: {r['status']} obj={r['objective']} "
              f"pivots={r['iterations']} time={r['runtime']:.4f}s")
    write_results(args.out, res_rows)
    write_solution(args.solution, sol_rows)
    if args.dual:
        write_dual(args.dual, dual_rows)


def main():
    ap = argparse.ArgumentParser(description="Simplex LP solver")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lp = sub.add_parser("lp", help="solve LP instances")
    lp.add_argument("--input", required=True, help=".dat 文件或目录")
    lp.add_argument("--rule", default="largest", choices=["largest", "random"])
    lp.add_argument("--seed", type=int, default=None)
    lp.add_argument("--out", default="results.tsv")
    lp.add_argument("--solution", default="solution.tsv")
    lp.add_argument("--dual", default=None, help="可选：输出 dual.tsv")
    lp.set_defaults(func=run_lp)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
