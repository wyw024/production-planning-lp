# 生产计划与线性规划：单纯形法及换入策略比较

本项目使用 **Python + NumPy** 实现单纯形表法求解器，求解生产计划类线性规划问题，并比较 `largest` 与 `random` 两种换入变量策略在不同数据集上的表现。

求解模型：
`max cᵀx, Ax ≤ b, x ≥ 0`（b ≥ 0）

程序支持最优解、目标函数值、换基次数和运行时间输出，并可从最优单纯形表中提取对偶解（影子价格）。**SciPy/HiGHS 仅用于交叉验证，不参与实际求解。**

## 项目功能

- **单纯形法求解：** 使用松弛变量构造初始基，通过最小比值检验和主元变换完成迭代。
- **换入策略比较：** `largest` 选择绝对值最大的负检验数；`random` 在候选变量中等概率随机选择。
- **对偶解提取：** 从最优表中提取对偶最优解。
- **正确性验证：** 使用 pytest 自动化测试，并与 SciPy 的 HiGHS 求解器交叉核对。
- **性能实验：** 统计换基次数、求解时间和 Python 内存跟踪峰值，生成 CSV 汇总表和图表。

## 环境配置

建议使用 Python 3.10 或更高版本。在项目根目录安装依赖：

```bash
pip install -r requirements.txt
```

主要依赖：NumPy（数值计算）、SciPy（结果核对）、pandas（实验汇总）、Matplotlib（绘图）、pytest（自动化测试）。

## 快速开始

### 1. 求解实例

```bash
python main.py lp --input data/example1.dat --rule largest --out results.tsv --solution solution.tsv
```

使用随机策略并输出对偶解：

```bash
python main.py lp --input data/example1.dat --rule random --seed 0 --out results.tsv --solution solution.tsv --dual dual.tsv
```

`--input` 也可以指定目录，程序会递归读取其中的 `.dat` 文件。

### 2. 自动化测试与 SciPy 核对

```bash
python -m pytest -q
python tests/validate_all.py
```

批量验证结果写入 `results/validation_report.csv`。如需跳过大规模数据：

```bash
python tests/validate_all.py --skip sparse_1000
```

### 3. 基准实验与绘图

```bash
# worst_case
python experiments/benchmark.py --input data/worst_case --reps 30 --out results/worst_case.csv
python experiments/plot_results.py --csv results/worst_case.csv --out results/worst_case.png

# sparse_500
python experiments/benchmark.py --input data/sparse_500 --reps 30 --out results/sparse_500.csv
python experiments/plot_results.py --csv results/sparse_500.csv --out results/sparse_500.png
```

`largest` 为确定性策略，每个实例运行一次；`random` 按 `--reps` 指定次数运行，随机种子从 0 开始。绘图脚本同时生成同名 `_summary.csv`。`worst_case` 图以问题规模为横轴，并使用对数纵轴。

大规模实验可减少重复次数并跳过内存测量：

```bash
python experiments/benchmark.py --input data/sparse_1000 --reps 5 --skip-memory --out results/sparse_1000.csv
```

### 4. 换基过程机制分析

记录候选变量数量、检验数、换入步长和目标函数增量：

```bash
python experiments/analyze_pivots.py --input data/sparse_500 --seeds 10 --out results/pivot_analysis.csv
python experiments/analyze_pivots.py --input data/worst_case --seeds 30 --out results/pivot_analysis_worst_case.csv
```

## 实验结果概览

- **Klee–Minty 型 `worst_case`：** `largest` 的换基次数为 $2^n-1$，在 \(n=16\) 时达到 65,535 次；`random` 在当前实验范围内平均换基次数明显较少。
- **随机稀疏数据 `sparse_500`：** `largest` 的换基次数约为 810～1,123；`random` 的平均换基次数约为 1,738～1,816。`largest` 在这些稀疏实例上表现更好。
- **机制解释：** 每次换基的目标函数增量由检验数与换入步长共同决定。`largest` 只优先考虑检验数大小，因此在不同数据结构下可能产生不同结果，不能据此断言某种策略在所有实例上都更优。

详细实验设置、统计口径和结果分析见 [实验报告](docs/experiment_report.md)。

### 代表性结果图

**worst_case**

![worst_case 实验结果](results/worst_case.png)

**sparse_500**

![sparse_500 实验结果](results/sparse_500.png)

## 项目目录

```text
production-planning-lp/
├── main.py                    # 命令行入口
├── simplex.py                 # 单纯形表法核心求解过程
├── pivot_rules.py             # largest、random 换入策略
├── data_loader.py             # .dat 数据读取及目录递归收集
├── result_writer.py           # 最优值、原变量解和对偶解输出
├── requirements.txt           # Python 依赖
├── data/                      # 线性规划实例数据
│   ├── small/                 # 小规模实例
│   ├── edge_cases/            # 无界、退化、多重最优等边界实例
│   ├── worst_case/            # Klee–Minty 型最坏情形实例
│   ├── sparse_100/            # 100 规模稀疏实例
│   ├── sparse_200/            # 200 规模稀疏实例
│   ├── sparse_500/            # 500×500 稀疏实例
│   ├── sparse_1000/           # 1000 规模稀疏实例
│   └── dense_500/             # 500×500 稠密实例
├── tests/                     # 自动化测试与 SciPy 交叉验证
│   └── validate_all.py        # 全数据集批量验证
├── experiments/               # 性能实验、过程分析与绘图
│   ├── benchmark.py            # 基准实验及原始 CSV 记录
│   ├── analyze_pivots.py       # 换基过程机制分析
│   ├── plot_results.py         # 实验图和汇总 CSV 生成
│   └── summarize_all.py        # 多组实验结果汇总
├── docs/                      # 算法、实验和测试文档
│   ├── algorithm.md            # 单纯形法、对偶解及 worst_case 理论分析
│   ├── experiment_design.md    # 实验设计、环境、指标与复现方法
│   ├── experiment_report.md    # 实验数据、结果对比及机制分析
│   └── test_report.md          # 正确性测试方法、结果和局限
└── results/                   # 原始实验数据、汇总数据、图表和验证报告
    ├── overview.csv            # 多组实验汇总
    ├── worst_case.csv          # worst_case 原始实验记录
    ├── sparse_500.csv          # sparse_500 原始实验记录
    ├── pivot_analysis.csv      # sparse_500 换基过程分析
    └── validation_report.csv   # SciPy/HiGHS 交叉验证记录
```

注：`results/` 还包含其他数据集的 CSV、汇总文件和图表；上面仅列出主要文件。`data/` 中的实例以仓库实际提交内容为准。

## 文档导航

| 文档 | 内容 |
|---|---|
| [算法说明](docs/algorithm.md) | 标准型、单纯形表、换入/换出、对偶解提取及 `worst_case` 的 $2^n-1$ 换基次数分析 |
| [实验设计](docs/experiment_design.md) | 数据集、实验环境、指标定义、重复次数和复现命令 |
| [实验报告](docs/experiment_report.md) | `worst_case`、`sparse_500` 等结果，均值与标准差及策略差异分析 |
| [正确性测试报告](docs/test_report.md) | pytest 覆盖、SciPy/HiGHS 对照结果、误差指标和测试局限 |

## 正确性验证

测试报告记录了 **37 个实例 × 2 种换入策略，共 74 组 SciPy/HiGHS 对照，全部通过**。最大目标值相对误差为 $8.7\times10^{-13}$，最大约束违反为 $4.6\times10^{-13}$，最大对偶间隙为 $2.4\times10^{-14}$。

完整记录见 [`results/validation_report.csv`](results/validation_report.csv)，验证标准见 [正确性测试报告](docs/test_report.md)。

## 当前局限

- 当前实现使用稠密单纯形表；输入数据稀疏时，内部并非专门的稀疏矩阵求解实现。
- 尚未实现完整的防循环规则，退化实例可能触发迭代上限。
- `tracemalloc` 记录的是 Python 内存跟踪峰值，不等同于进程实际 RSS。
- 运行时间受硬件和系统负载影响，跨设备比较绝对时间时需谨慎。

后续可考虑加入 Bland 换入规则、改进退化处理，并探索修正单纯形法及稀疏矩阵实现。

## 小组分工

| 成员 | 主要工作 |
|---|---|
| 吴优婉（A） | 单纯形求解核心、命令行入口、数据读取与结果输出 |
| 唐鑫磊（B） | 换入策略实现及 `worst_case` 理论分析 |
| 王小稳（C） | 自动化测试、边界情况测试及 SciPy/HiGHS 正确性核对 |
| 王振辉（D） | 基准实验、换基过程分析、结果汇总与可视化 |


