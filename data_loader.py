"""读取 .dat 实例（负责人：成员 A）。

格式：第 1 行 m n；第 2 行 c1..cn；之后 m 行，每行 ai1..ain bi。
"""
from pathlib import Path

import numpy as np


def load_instance(file_path):
    """返回 (c, A, b)。"""
    tokens = Path(file_path).read_text().split()
    m, n = int(tokens[0]), int(tokens[1])
    vals = np.array(tokens[2:], dtype=float)
    if vals.size != n + m * (n + 1):
        raise ValueError(f"{file_path}: expected {n + m * (n + 1)} numbers, got {vals.size}")
    c = vals[:n]
    M = vals[n:].reshape(m, n + 1)
    return c, M[:, :n].copy(), M[:, n].copy()


def collect_instances(path):
    """path 为文件 -> [path]；为目录 -> 其下所有 .dat（递归，按名字排序）。"""
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(p.rglob("*.dat"))
