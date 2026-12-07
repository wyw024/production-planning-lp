"""读取 benchmark CSV，汇总 largest vs random 并绘图（负责人：成员 D）。

python experiments/plot_results.py --csv results/worst_case.csv --out results/worst_case.png

worst_case 自动使用“规模 n + 对数纵轴”的折线图；其他数据使用分组柱状图。
summary CSV 同时保留均值、样本标准差和每组的运行次数。
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def summarize(df):
    g = df.groupby(["instance", "rule"])
    s = g.agg(runs=("iterations", "size"),
              iters_mean=("iterations", "mean"),
              iters_std=("iterations", "std"),
              time_mean=("runtime_s", "mean"),
              time_std=("runtime_s", "std"),
              mem_mean=("peak_mem_mb", "mean"),
              mem_std=("peak_mem_mb", "std")).reset_index()
    # 单次运行没有样本标准差，显示为 0；未测内存时也保持数值列便于后续处理。
    return s.fillna(0)


def plot_worst_case(s, out_png):
    instances = s[["instance"]].drop_duplicates()
    instances["n"] = instances["instance"].str.extract(r"wc_n(\d+)").astype(int)
    instances = instances.sort_values("n")
    inst = instances["instance"].tolist()
    n_values = instances["n"].to_numpy()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for rule in ["largest", "random"]:
        d = s[s["rule"] == rule].set_index("instance").reindex(inst)
        ax[0].errorbar(n_values, d["iters_mean"], yerr=d["iters_std"],
                       marker="o", capsize=3, label=rule)
        ax[1].plot(n_values, d["time_mean"], marker="o", label=rule)

    for a, title, ylabel in [
            (ax[0], "Worst-case pivots", "Pivots (mean ± std, log scale)"),
            (ax[1], "Worst-case runtime", "Runtime (mean, s, log scale)")]:
        a.set_yscale("log")
        a.set_xticks(n_values)
        a.set_xlabel("Problem size n")
        a.set_ylabel(ylabel)
        a.set_title(title)
        a.grid(True, which="both", alpha=0.25)
        a.legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_bars(s, out_png):
    inst = sorted(s["instance"].unique())
    x = np.arange(len(inst))
    offsets = {"largest": -0.2, "random": 0.2}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for rule in ["largest", "random"]:
        d = s[s["rule"] == rule].set_index("instance").reindex(inst)
        ax[0].bar(x + offsets[rule], d["iters_mean"], 0.4,
                  yerr=d["iters_std"], capsize=3, label=rule)
        ax[1].bar(x + offsets[rule], d["time_mean"], 0.4,
                  yerr=d["time_std"], capsize=3, label=rule)
    for a, title, ylabel in [
            (ax[0], "Pivots", "Pivots (mean ± std)"),
            (ax[1], "Runtime", "Runtime (mean ± std, s)")]:
        a.set_xticks(x)
        a.set_xticklabels(inst, rotation=60, ha="right", fontsize=8)
        a.set_title(title)
        a.set_ylabel(ylabel)
        a.grid(True, axis="y", alpha=0.25)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot(csv_path, out_png):
    df = pd.read_csv(csv_path)
    s = summarize(df)
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    is_worst_case = s["instance"].astype(str).str.fullmatch(r"wc_n\d+").all()
    if is_worst_case:
        plot_worst_case(s, out_path)
    else:
        plot_bars(s, out_path)

    summary_path = out_path.with_name(out_path.stem + "_summary.csv")
    s.to_csv(summary_path, index=False)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results/plot.png")
    a = ap.parse_args()
    plot(a.csv, a.out)
