# 生产计划与线性规划 —— 单纯形法及换入策略比较

高级算法设计与分析 · 大作业 题 05。
求解 `max cᵀx, Ax ≤ b, x ≥ 0`（b ≥ 0），用单纯形表法实现，比较 `largest`（检验数绝对值最大）与 `random` 两种换入策略。

## 环境
```bash
pip install -r requirements.txt
```
SciPy 仅用于核对结果，不参与求解。

## 运行
```bash
# 单个实例或整个目录
python main.py lp --input data/example1.dat --rule largest --out results.tsv --solution solution.tsv
python main.py lp --input data/sparse_100 --rule random --seed 0 --dual dual.tsv

# 测试
python -m pytest -q

# 全量对 SciPy 核对 / 机制分析
python tests/validate_all.py
python experiments/analyze_pivots.py --input data/sparse_500 --seeds 10 --out results/pivot_analysis.csv

# 实验 + 绘图
python experiments/benchmark.py --input data/worst_case --reps 30 --out results/worst_case.csv
python experiments/plot_results.py --csv results/worst_case.csv --out results/worst_case.png
```

## 目录与负责人
| 路径 | 内容 | 负责 |
|---|---|---|
| `main.py` `simplex.py` `data_loader.py` `result_writer.py` | 入口、单纯形核心、读写 | A |
| `pivot_rules.py` | 换入策略 | B |
| `tests/` | 正确性与边界测试、SciPy 核对 | C |
| `experiments/` `docs/experiment_design.md` | 基准实验、绘图 | D |
| `data/` | 题目提供的数据集 | A 上传 |

## 统一接口（改动前先开 Issue）
- `load_instance(path) -> (c, A, b)`
- `choose_entering_variable(reduced_costs, eligible, rule, rng) -> 列号(0起)`
- `solve_lp(c, A, b, pivot_rule, seed, tol, max_iter) -> {status, objective, x, dual, iterations, runtime}`
- 输出：`results.tsv` / `solution.tsv` / 可选 `dual.tsv`，下标从 1 起，只写非零，12 位有效数字。

## 协作规则
各自在 `feature/*` 分支开发，PR 合并到 `main`，组长审核；合并前 `pytest` 必须通过。
