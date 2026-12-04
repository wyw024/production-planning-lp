"""汇总所有 benchmark 结果，生成总表和汇报用对比图（负责人：成员 D）。

python experiments/summarize_all.py --results-dir results

输出：
  results/overview.csv   所有实验的汇总表
  results/scaling.png    稀疏数据规模增长对比（largest vs random）
  results/density.png    500 规模下 sparse vs dense 对比
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATASETS = ["sparse_100", "sparse_200", "sparse_500", "sparse_1000",
            "dense_500", "worst_case"]
SIZE_MAP = {"sparse_100": 100, "sparse_200": 200, "sparse_500": 500,
            "sparse_1000": 1000, "dense_500": 500, "worst_case": None}
SPARSE_DATASETS = ["sparse_100", "sparse_200", "sparse_500", "sparse_1000"]
DENSITY_DATASETS = ["sparse_500", "dense_500"]


def load_summaries(results_dir):
    frames = []
    for name in DATASETS:
        path = results_dir / f"{name}_summary.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df.insert(0, "dataset", name)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no *_summary.csv found under {results_dir}")
    return pd.concat(frames, ignore_index=True)


def aggregate(all_df, datasets):
    d = all_df[all_df["dataset"].isin(datasets)].copy()
    agg = d.groupby(["dataset", "rule"]).agg(
        iters_mean=("iters_mean", "mean"),
        iters_std=("iters_mean", "std"),
        time_mean=("time_mean", "mean"),
        time_std=("time_mean", "std"),
        mem_mean=("mem_mean", "mean"),
        mem_std=("mem_std", "std"),
    ).reset_index()
    agg["size"] = agg["dataset"].map(SIZE_MAP)
    return agg


def plot_scaling(agg, out_png):
    agg = agg.sort_values("size")
    x = agg["size"].unique()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for rule in ["largest", "random"]:
        d = agg[agg["rule"] == rule].sort_values("size")
        ax[0].errorbar(d["size"], d["iters_mean"], yerr=d["iters_std"],
                       marker="o", capsize=3, label=rule)
        ax[1].errorbar(d["size"], d["time_mean"], yerr=d["time_std"],
                       marker="o", capsize=3, label=rule)
    for a, title, ylabel in [
            (ax[0], "Sparse scaling: pivots", "Pivots (mean ± std, log scale)"),
            (ax[1], "Sparse scaling: runtime", "Runtime (mean ± std, s, log scale)")]:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks(x)
        a.set_xticklabels([str(v) for v in x])
        a.set_xlabel("Problem size n")
        a.set_ylabel(ylabel)
        a.set_title(title)
        a.grid(True, which="both", alpha=0.25)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_density(agg, out_png):
    datasets = DENSITY_DATASETS
    x = np.arange(len(datasets))
    offsets = {"largest": -0.2, "random": 0.2}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for rule in ["largest", "random"]:
        d = agg[agg["rule"] == rule].set_index("dataset").reindex(datasets)
        ax[0].bar(x + offsets[rule], d["iters_mean"], 0.4,
                  yerr=d["iters_std"], capsize=3, label=rule)
        ax[1].bar(x + offsets[rule], d["time_mean"], 0.4,
                  yerr=d["time_std"], capsize=3, label=rule)
    for a, title, ylabel in [
            (ax[0], "500 variables: sparse vs dense pivots", "Pivots (mean ± std)"),
            (ax[1], "500 variables: sparse vs dense runtime", "Runtime (mean ± std, s)")]:
        a.set_xticks(x)
        a.set_xticklabels(datasets)
        a.set_title(title)
        a.set_ylabel(ylabel)
        a.grid(True, axis="y", alpha=0.25)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()
    results_dir = Path(a.results_dir)
    all_df = load_summaries(results_dir)

    overview_path = results_dir / "overview.csv"
    all_df.to_csv(overview_path, index=False)

    sparse_agg = aggregate(all_df, SPARSE_DATASETS)
    plot_scaling(sparse_agg, results_dir / "scaling.png")

    density_agg = aggregate(all_df, DENSITY_DATASETS)
    plot_density(density_agg, results_dir / "density.png")
    print(f"overview: {overview_path}")
    print(f"scaling: {results_dir / 'scaling.png'}")
    print(f"density: {results_dir / 'density.png'}")


if __name__ == "__main__":
    main()
