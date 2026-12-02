"""输出 results.tsv / solution.tsv / dual.tsv（负责人：成员 A）。"""
import numpy as np

ZERO_TOL = 1e-12


def fmt(v):
    return f"{v:.12g}"  # 12 位有效数字 (>= 8)


def write_results(path, rows):
    """rows: [(instance_id, status, objective_or_None)]"""
    with open(path, "w") as f:
        f.write("instance_id\tstatus\tobjective\n")
        for iid, status, obj in rows:
            f.write(f"{iid}\t{status}\t{'' if obj is None else fmt(obj)}\n")


def write_solution(path, rows):
    """rows: [(instance_id, x_array_or_None)]；只写非零变量，下标从 1 开始。"""
    with open(path, "w") as f:
        f.write("instance_id\tvar\tvalue\n")
        for iid, x in rows:
            if x is None:
                continue
            for j in np.flatnonzero(np.abs(x) > ZERO_TOL):
                f.write(f"{iid}\t{j + 1}\t{fmt(x[j])}\n")


def write_dual(path, rows):
    """rows: [(instance_id, y_array_or_None)]；row 从 1 开始，只写非零项。"""
    with open(path, "w") as f:
        f.write("instance_id\trow\tvalue\n")
        for iid, y in rows:
            if y is None:
                continue
            for i in np.flatnonzero(np.abs(y) > ZERO_TOL):
                f.write(f"{iid}\t{i + 1}\t{fmt(y[i])}\n")
