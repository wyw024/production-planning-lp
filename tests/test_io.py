"""数据读取与实例收集测试（负责人：成员 C）。"""
import numpy as np
import pytest

from data_loader import collect_instances, load_instance


def _write(path, text):
    path.write_text(text)
    return path


def test_load_instance(tmp_path):
    p = _write(tmp_path / "x.dat", "2 3\n1 2 3\n1 0 0 10\n0 1 0 20\n")
    c, A, b = load_instance(p)
    assert c == pytest.approx([1.0, 2.0, 3.0])
    np.testing.assert_allclose(A, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert b == pytest.approx([10.0, 20.0])


def test_load_instance_bad_count_raises(tmp_path):
    p = _write(tmp_path / "bad.dat", "1 2\n1 2\n1 2\n")
    with pytest.raises(ValueError):
        load_instance(p)


def test_load_instance_empty_and_header_only_raise(tmp_path):
    empty = _write(tmp_path / "empty.dat", "")
    with pytest.raises((ValueError, IndexError)):
        load_instance(empty)
    header_only = _write(tmp_path / "header.dat", "2 3\n")
    with pytest.raises(ValueError):
        load_instance(header_only)


def test_collect_instances_file_and_directory(tmp_path):
    a = _write(tmp_path / "a.dat", "1 1\n1\n1 1\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    b = _write(sub / "b.dat", "1 1\n1\n1 1\n")
    _write(tmp_path / "notes.txt", "ignore me")
    assert collect_instances(a) == [a]
    assert collect_instances(tmp_path) == [a, b]
