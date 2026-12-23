"""构建 cas-dc LaTeX 论文：同步 figures/ 并用 XeLaTeX 编译两遍。

运行：`mise run paper:build` 或 `uv run python scripts/build_paper.py`
产出：`paper/cas-dc/main.pdf`
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper" / "cas-dc"
FIG_SRC = ROOT / "figures"
FIG_DST = PAPER_DIR / "figures"
AUX_SUFFIXES = (".aux", ".log", ".abs", ".out")


def main() -> int:
    xelatex = shutil.which("xelatex")
    if xelatex is None:
        fallback = Path.home() / ".TinyTeX" / "bin" / "x86_64-linux" / "xelatex"
        if fallback.exists():
            xelatex = str(fallback)
            os.environ["PATH"] = str(fallback.parent) + os.pathsep + os.environ.get("PATH", "")
        print("xelatex not found: install a TeX distribution with cas-dc (els-cas-templates)", file=sys.stderr)
        return 1
    FIG_DST.mkdir(parents=True, exist_ok=True)
    # stats-003：若正式结果存在，先从结果 JSON 重新生成表与图（同源），失败即构建失败
    real_result = ROOT / "results" / "e4_real.json"
    if real_result.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_bpz_report", ROOT / "experiments" / "report.py"
        )
        if spec is None or spec.loader is None:
            print("cannot load experiments/report.py", file=sys.stderr)
            return 1
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        try:
            report.run(
            real_result,
            protocol_path=ROOT / "experiments" / "protocols" / "e4_real.yaml",
            meta_path=ROOT / "results" / "e4_real_run_meta.json",
            run_root=ROOT / "results",
        )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"report generation failed: {exc}", file=sys.stderr)
            return 1
    for png in sorted(FIG_SRC.glob("*.png")):
        shutil.copy2(png, FIG_DST / png.name)
    for _ in range(2):
        proc = subprocess.run(
            [xelatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=PAPER_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print(proc.stdout[-3000:], file=sys.stderr)
            return proc.returncode
    pdf = PAPER_DIR / "main.pdf"
    if not pdf.exists():
        print("main.pdf was not produced", file=sys.stderr)
        return 1
    log = (PAPER_DIR / "main.log").read_text(encoding="utf-8", errors="replace")
    missing = log.count("Missing character")
    pages = log.rsplit("Output written on main.pdf (", 1)[-1].split(" ", 1)[0] if "Output written" in log else "?"
    print(f"paper built: {pdf} ({pdf.stat().st_size} bytes, {pages} pages, missing_chars={missing})")
    for suffix in AUX_SUFFIXES:
        (PAPER_DIR / f"main{suffix}").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
