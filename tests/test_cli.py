"""命令行入口集成测试（负责人：成员 C）。"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _run(tmp_path, input_path, rule="largest", seed=None):
    out = tmp_path / "r.tsv"
    sol = tmp_path / "s.tsv"
    dual = tmp_path / "d.tsv"
    cmd = [sys.executable, str(ROOT / "main.py"), "lp",
           "--input", str(input_path), "--rule", rule,
           "--out", str(out), "--solution", str(sol), "--dual", str(dual)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    cp = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    return cp, out, sol, dual


def test_cli_single_instance(tmp_path):
    cp, out, sol, dual = _run(tmp_path, DATA / "example1.dat")
    assert "example1: optimal" in cp.stdout
    assert out.read_text().splitlines()[1].split("\t")[0] == "example1"
    assert out.read_text().splitlines()[1].split("\t")[1] == "optimal"
    assert sol.exists() and len(sol.read_text().splitlines()) > 1
    assert dual.exists() and len(dual.read_text().splitlines()) > 1


def test_cli_directory_input_with_seed(tmp_path):
    cp, out, _, _ = _run(tmp_path, DATA / "small", rule="random", seed=0)
    assert len(out.read_text().splitlines()) == 1 + 7
