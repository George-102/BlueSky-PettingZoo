"""构建 cas-dc LaTeX 论文：同步图表并用 XeLaTeX 编译两遍。

运行：`mise run paper:build` 或 `uv run python scripts/build_paper.py`
产出：`paper/cas-dc/main.pdf`

约束：
- xelatex 不在 PATH 时回退查找 `~/.TinyTeX/bin/x86_64-linux/xelatex`（找不到则提示 `mise run paper:deps`）；
- 每次构建前自动生成静态 Noto CJK 字体的 `bpz-fonts.tex`（缺失静态字体时报错退出）；
- 先从结果 JSON 重生成表与图并做结果门禁校验，再同步到 `paper/cas-dc/figures`；
- 编译两遍后 `missing_chars` 必须严格为 0，否则非零退出。
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper" / "cas-dc"
FIG_SRC = ROOT / "figures"
FIG_DST = PAPER_DIR / "figures"
AUX_SUFFIXES = (".aux", ".log", ".abs", ".out")


def resolve_xelatex(home: Path | None = None) -> str | None:
    found = shutil.which("xelatex")
    if found:
        return found
    base = home if home is not None else Path.home()
    fallback = base / ".TinyTeX" / "bin" / "x86_64-linux" / "xelatex"
    return str(fallback) if fallback.exists() else None


def run_xelatex_passes(
    xelatex: str,
    paper_dir: str | Path,
    *,
    passes: int = 2,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[Path, str, int]:
    paper_path = Path(paper_dir)
    proc: subprocess.CompletedProcess[str] | None = None
    for _ in range(passes):
        proc = runner(
            [xelatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=paper_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"xelatex 编译失败 (rc={proc.returncode}):\n{(proc.stdout or '')[-3000:]}\n{(proc.stderr or '')[-1000:]}")
    pdf = paper_path / "main.pdf"
    if not pdf.exists() or pdf.stat().st_size < 1000:
        raise RuntimeError("main.pdf 未生成或文件异常过小（疑似损坏 PDF）")
    log = (paper_path / "main.log").read_text(encoding="utf-8", errors="replace")
    missing = log.count("Missing character")
    pages = log.rsplit("Output written on main.pdf (", 1)[-1].split(" ", 1)[0] if "Output written" in log else "?"
    return pdf, pages, missing


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_pdf_math_text(extracted_text: str) -> None:
    """若 PDF 文本提取出现 `*` 紧跟数字（math minus 映射错误的特征），拒绝通过。"""
    import re

    bad = re.findall(r"\*\d+(?:\.\d+)?", extracted_text)
    if bad:
        raise ValueError(f"PDF 负号字形映射异常（负号被渲染为 * 形符号）: 示例 {bad[:8]}")


def check_pdf_repro_hashes(extracted_text: str, manifest: dict[str, Any]) -> None:
    """核验附录协议表中每个完整 64 位 SHA-256 都可在 PDF 文本中提取（防止表格越界裁切）。"""
    compact = "".join(extracted_text.split())
    missing = [p["file"] for p in manifest["protocols"] if p["sha256"] not in compact]
    if missing:
        raise ValueError(f"PDF 附录协议 SHA-256 不完整或被裁切: {missing}")


def _ensure_fonts() -> None:
    setup_tex = _load_module("_bpz_setup_tex", ROOT / "scripts" / "setup_tex_env.py")
    setup_tex.ensure_fonts_tex(PAPER_DIR)


def main() -> int:
    xelatex = resolve_xelatex()
    if xelatex is None:
        print(
            "xelatex not found: run `mise run paper:deps` to install user-level TinyTeX + cas-dc",
            file=sys.stderr,
        )
        return 1
    os.environ["PATH"] = str(Path(xelatex).parent) + os.pathsep + os.environ.get("PATH", "")

    try:
        _ensure_fonts()
    except (OSError, ValueError) as exc:
        print(f"font config generation failed: {exc}", file=sys.stderr)
        return 1

    repro_check = _load_module("_bpz_repro_check", ROOT / "scripts" / "build_repro_checklist.py")
    try:
        repro_check.verify_sync(ROOT)
    except (ValueError, FileNotFoundError) as exc:
        print(f"repro checklist sync check failed: {exc}", file=sys.stderr)
        return 1

    real_result = ROOT / "results" / "e4_real.json"
    if real_result.exists():
        try:
            report = _load_module("_bpz_report", ROOT / "experiments" / "report.py")
            report.run(
                real_result,
                protocol_path=ROOT / "experiments" / "protocols" / "e4_real.yaml",
                meta_path=ROOT / "results" / "e4_real_run_meta.json",
                run_root=ROOT / "results",
            )
        except Exception as exc:  # noqa: BLE001 - 图表/报表任一失败都必须使论文构建失败
            print(f"report/figure generation failed: {exc}", file=sys.stderr)
            return 1
        # stats-004：report.run 刚完成 table vs results JSON 校验；此处核验宏定义、numbers.tex 同步与正文引用
        checker = _load_module("_bpz_check_paper_numbers", ROOT / "experiments" / "check_paper_numbers.py")
        try:
            checker.run_checks(
                result_path=real_result,
                table_path=ROOT / "results" / "tables" / "stats_table.json",
                macros_path=ROOT / "results" / "tables" / "e4_real_macros.tex",
                tex_paths=[PAPER_DIR / "repro_appendix.tex", PAPER_DIR / "main.tex"],
                min_macros=10,
                skip_table_consistency=True,
                extra_tables_path=ROOT / "results" / "tables" / "paper_extra_tables.json",
                results_dir=ROOT / "results",
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"paper number consistency check failed: {exc}", file=sys.stderr)
            return 1

    FIG_DST.mkdir(parents=True, exist_ok=True)
    for png in sorted(FIG_SRC.glob("*.png")):
        shutil.copy2(png, FIG_DST / png.name)

    try:
        pdf, pages, missing = run_xelatex_passes(xelatex, PAPER_DIR, passes=2)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"paper built: {pdf} ({pdf.stat().st_size} bytes, {pages} pages, missing_chars={missing})")
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        extracted = subprocess.run(
            [pdftotext, "-raw", str(pdf), "-"], capture_output=True, text=True, encoding="utf-8", errors="replace"
        ).stdout
        try:
            check_pdf_math_text(extracted)
            manifest = json.loads((ROOT / "results" / "tables" / "repro_manifest.json").read_text(encoding="utf-8"))
            check_pdf_repro_hashes(extracted, manifest)
        except (ValueError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if missing != 0:
        log_text = (PAPER_DIR / "main.log").read_text(encoding="utf-8", errors="replace")
        uniq = sorted({ln for ln in log_text.splitlines() if "Missing character" in ln})
        for ln in uniq[:10]:
            print("  " + ln, file=sys.stderr)
        print(f"missing_chars={missing} != 0: refuse to pass paper build", file=sys.stderr)
        return 1
    for suffix in AUX_SUFFIXES:
        (PAPER_DIR / f"main{suffix}").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
