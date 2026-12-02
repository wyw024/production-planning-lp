"""读取 benchmark CSV，按实例汇总 largest vs random(均值±标准差) 并绘图（负责人：成员 D）。

python experiments/plot_results.py --csv results/worst_case.csv --out results/worst_case.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def summarize(df):
    g = df.groupby(["instance", "rule"])
    s = g.agg(iters_mean=("iterations", "mean"), iters_std=("iterations", "std"),
              time_mean=("runtime_s", "mean"), mem_mean=("peak_mem_mb", "mean")).reset_index()
    return s.fillna(0)


def plot(csv_path, out_png):
    df = pd.read_csv(csv_path)
    s = summarize(df)
    inst = sorted(s["instance"].unique())
    x = np.arange(len(inst))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, rule in enumerate(["largest", "random"]):
        d = s[s["rule"] == rule].set_index("instance").reindex(inst)
        ax[0].bar(x + 0.4 * k, d["iters_mean"], 0.4, yerr=d["iters_std"], label=rule)
        ax[1].bar(x + 0.4 * k, d["time_mean"], 0.4, label=rule)
    for a, t in zip(ax, ["Pivots (mean ± std)", "Runtime (s)"]):
        a.set_xticks(x + 0.2)
        a.set_xticklabels(inst, rotation=60, ha="right", fontsize=7)
        a.set_title(t)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    s.to_csv(out_png.rsplit(".", 1)[0] + "_summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results/plot.png")
    a = ap.parse_args()
    plot(a.csv, a.out)
