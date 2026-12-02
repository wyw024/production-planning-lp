# 实验设计（负责人：成员 D）

| 数据 | 目的 | 规则 | 重复 |
|---|---|---|---|
| example1 / small / edge_cases | 正确性（C） | largest, random | 1 / 多 seed |
| worst_case | 重点：换基次数 largest vs random | largest ×1，random ×30 | 30 |
| sparse_500 | 重点：换基次数与时间 | largest ×1，random ×30 | 30 |
| sparse_100/200/1000、dense_500 | 扩展：规模与稠密度 | 同上（1000 可减少重复） | ≤30 |

记录：换基次数、运行时间、峰值内存（tracemalloc）、目标值（与 SciPy 对比）。
复现：`python experiments/benchmark.py --input <dir> --reps 30 --out results/<name>.csv`
