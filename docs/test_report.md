# 正确性测试说明（成员 C 负责）

## 1. 核对方法
SciPy（`linprog`, HiGHS）**只用于核对，不参与求解**。对 `data/` 下每个实例，分别用 `largest` 和 `random`（`seed=0`）求解，与 SciPy 比较：

| 检查项 | 通过标准 |
|---|---|
| 状态 `optimal / unbounded` | 与 SciPy 一致 |
| 目标值相对误差 `|obj − ref| / max(1,|ref|)` | < 1e-6（题目验收标准） |
| 非负性 `min(x)` | ≥ −1e-9 |
| 约束违反 `max((Ax−b)⁺ / (1+|b|))` | ≤ 1e-6 |
| 自洽 `|cᵀx − obj|` | 相对 < 1e-6 |
| 强对偶 `|bᵀy − obj|` | 相对 < 1e-6 |
| 对偶可行 `max((c−Aᵀy)⁺)` 与 `min(y)` | ≤ 1e-6 |

## 2. 结果（`results/validation_report.csv`）
共 **74 组（37 个实例 × 2 种规则），全部通过，失败 0**。下表为各组中最大误差：

| 数据组 | 实例数 | 组数 | 通过 | 目标值最大相对误差 | 最大约束违反 | 最大对偶间隙 |
|---|---:|---:|---:|---:|---:|---:|
| example1 | 1 | 2 | 2 | 0 | 0 | 0 |
| small | 7 | 14 | 14 | 6.5e-16 | 2.9e-16 | 3.5e-16 |
| edge_cases | 8 | 16 | 16 | 1.4e-16 | 0 | 4.1e-16 |
| worst_case | 7 | 14 | 14 | 0 | 0 | 0 |
| sparse_100 | 3 | 6 | 6 | 7.9e-16 | 1.1e-14 | 3.5e-15 |
| sparse_200 | 3 | 6 | 6 | 1.7e-15 | 3.9e-14 | 3.5e-15 |
| sparse_500 | 3 | 6 | 6 | 2.7e-14 | 6.2e-14 | 5.2e-15 |
| dense_500 | 3 | 6 | 6 | 6.0e-14 | 3.4e-15 | 6.2e-16 |
| sparse_1000 | 2 | 4 | 4 | 8.7e-13 | 4.6e-13 | 2.4e-14 |

全局最大：目标值相对误差 8.7e-13（验收标准的约 1e-6 的百万分之一），约束违反 4.6e-13，对偶间隙 2.4e-14，所有 x 非负（最小值 0）。

### edge_cases 逐例
| 实例 | SciPy 状态 | 本程序（largest / random） | 目标值 |
|---|---|---|---|
| E01 | unbounded | unbounded / unbounded | 空 |
| E02 | optimal | optimal / optimal | 0 |
| E03 | optimal | optimal / optimal | 6 |
| E04 | optimal | optimal / optimal | 4 |
| E05 | optimal | optimal / optimal | 105 |
| E06 | optimal | optimal / optimal | 37 |
| E07 | optimal | optimal / optimal | 17 |
| E08 | unbounded | unbounded / unbounded | 空 |

两个无界实例（E01、E08）两种规则都正确判为 unbounded，`objective` 与 `x` 为空。

## 3. 自动测试（`pytest`）
| 文件 | 内容 |
|---|---|
| `tests/test_simplex.py` | example1（4140、换基 2 次、x=(120,180)）、两种规则、并列取最小下标、worst_case 换基 2ⁿ−1（n=4,6,8,10）、30 个随机实例对 SciPy、small 全部对 SciPy 并检验对偶、`max_iter` 触发 `iteration_limit`、非法规则报错、random 种子可复现 |
| `tests/test_edge_cases.py` | 无界、零目标、退化（b 含 0）、多重最优、`data/edge_cases` 逐个对 SciPy 并检验对偶、输出格式与至少 8 位有效数字 |
| `tests/test_dual.py` | bᵀy = cᵀx、Aᵀy ≥ c、y ≥ 0（随机实例 + small / edge_cases / worst_case / sparse_100），example1 的 y = (12, 18, 0) |
| `tests/test_io.py`、`tests/test_cli.py` | 数据读取、TSV 格式、命令行端到端 |

## 4. 运行方法
```bash
python -m pytest -q                         # 全部自动测试（约几秒）
python tests/validate_all.py                # 全量核对 data/，约 1 分钟，写 results/validation_report.csv
python tests/validate_all.py --skip sparse_1000   # 跳过最大的实例
```

## 5. 局限
- 退化实例只测了 `edge_cases` 中给出的和一个手造例子；按题目要求未处理退化循环，若出现循环会触发 `iteration_limit`。
- `random` 规则只核对了 `seed=0`；其余种子的正确性由 `benchmark.py` 的 30 次运行（所有 `status` 均为 `optimal`、目标值差 ~1e-14）间接覆盖。
