# 实验设计（负责人：成员 D）

## 1. 实验目的与数据

| 数据 | 目的 | 规则 | 重复 |
|---|---|---|---|
| example1 / small / edge_cases | 正确性（C 负责核对） | largest, random | 1 / 多 seed |
| worst_case | 重点：换基次数 largest vs random | largest ×1，random ×30 | 30 |
| sparse_500 | 重点：换基次数与时间 | largest ×1，random ×30 | 30 |
| sparse_100/200/1000、dense_500 | 扩展：规模与稠密度 | 同上（1000 可减少重复） | ≤30 |

比较同一实例、同一规则下的换基次数、求解时间和内存；同一实例的不同规则还应得到一致的最优目标值（允许数值误差）。

## 2. 指标与测量口径

- `iterations`：实际完成的换基次数。
- `runtime_s`：`solve_lp` 内部的求解时间，不包含数据读取和结果写盘。
- `peak_mem_mb`：`tracemalloc` 跟踪到的 Python 内存峰值，不等于整个进程的 RSS，也不保证覆盖全部 NumPy 底层分配。
- `seed`：随机种子；random 使用 `0..reps-1`，largest 为确定性算法，不需要种子。
- `run_id`：每次运行的编号，便于定位原始记录。

为避免测量工具影响结果，正式实验前先运行小例子预热。每次实验先在未开启 `tracemalloc` 的情况下计时，再用相同 seed 单独运行一次测量内存；第二次运行的时间不采用。大规模数据可使用 `--skip-memory` 跳过第二次运行，此时内存列留空。

random 的换基次数和时间报告均值与样本标准差（`ddof=1`）；largest 只运行一次，其标准差在汇总表中记为 0，不表示已经证明它没有波动。

## 3. 实验环境

| 项目 | 配置 |
|---|---|
| CPU | 12th Gen Intel Core i7-12650H |
| 内存 | 15.8 GiB |
| 操作系统 | Microsoft Windows 10 专业版 |
| Python | 3.13 |
| 主要依赖 | NumPy、SciPy、pandas、Matplotlib |

不同电脑的绝对运行时间不可直接比较；正式汇总时尽量使用同一台机器和同一虚拟环境。

## 4. 复现命令

在项目根目录运行：

```bash
python experiments/benchmark.py --input data/worst_case --reps 30 --out results/worst_case.csv
python experiments/plot_results.py --csv results/worst_case.csv --out results/worst_case.png

python experiments/benchmark.py --input data/sparse_500 --reps 30 --out results/sparse_500.csv
python experiments/plot_results.py --csv results/sparse_500.csv --out results/sparse_500.png

# 大规模数据可减少重复并跳过内存测量，报告中须注明实际设置
python experiments/benchmark.py --input data/sparse_1000 --reps 5 --skip-memory --out results/sparse_1000.csv
```

`benchmark.py` 生成原始 CSV；`plot_results.py` 生成图片及同名 `_summary.csv`。worst_case 自动使用规模 `n` 为横轴、对数纵轴的折线图，其他数据使用分组柱状图。原始结果和汇总结果均需保留，不得只保留图片。

## 5. 当前实验结论（初稿）

以下结果均在同一台机器上测得；`sparse_100` 与 `sparse_200` 为避免并行干扰，已单独重跑。`sparse_1000` 使用 5 次随机重复并跳过内存测量，报告中需注明。所有实验状态均为 `optimal`，同一实例在不同策略下的目标值差异在 \(10^{-14}\) 量级，可视为浮点误差。

| 数据 | largest 平均换基 | random 平均换基 | largest 平均时间 | random 平均时间 |
|---|---:|---:|---:|---:|
| sparse_100 | 48～124 | 179～261 | 0.0018～0.0040 s | 0.0069～0.0097 s |
| sparse_200 | 302～399 | 488～630 | 0.031～0.036 s | 0.051～0.063 s |
| sparse_500 | 810～1123 | 1738～1816 | 1.10～1.41 s | 2.27～2.42 s |
| sparse_1000 | 2098～2317 | 3757～3818 | 13.23～15.03 s | 24.76～25.09 s |
| dense_500 | 15～62 | 137～250 | 0.021～0.077 s | 0.175～0.318 s |
| worst_case | \(2^n-1\) | 3～34 | 0.00038～1.13 s | 0.00012～0.00079 s |

初步结论：

1. 在普通稀疏数据上，`largest` 的换基次数和时间都明显优于 `random`；规模越大，差距越明显。
2. 在 500 规模下，`dense_500` 的换基次数远少于 `sparse_500`，说明数据分布对单纯形法影响很大，不能只看矩阵规模。
3. `worst_case` 上 `largest` 严格呈现 \(2^n-1\) 的指数增长，而 `random` 在当前实验范围内增长缓慢；这说明换入变量选择策略会显著影响最坏情况复杂度。
4. `random` 的标准差明显大于 `largest`，说明随机策略的结果波动更大；`largest` 在同一实例上稳定。

汇总脚本会生成：

- `results/overview.csv`：所有实验的总表
- `results/scaling.png`：稀疏数据规模增长对比
- `results/density.png`：500 规模下 sparse 与 dense 对比

