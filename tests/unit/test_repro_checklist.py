"""paper-003：论文附录复现清单生成与 docs/reproducibility.md 同步一致性测试。"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TINY_ENV = {
    "python_version": "3.15.3",
    "os": "Linux",
    "cpu_model": "Test CPU",
    "physical_cores": 14,
    "logical_threads": 18,
    "memory_gib": 30.0,
    "device": "cpu",
    "cuda_available": False,
    "torch_version": "2.16.0+cpu",
    "bluesky_version": "1.1.1",
    "pettingzoo_version": "1.26.1",
    "gymnasium_version": "1.4.0",
    "numpy_version": "2.5.5",
    "tinytex_version": "v2026.12.04",
}


def _load():
    spec = importlib.util.spec_from_file_location("_brc_test", ROOT / "scripts" / "build_repro_checklist.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def brc():
    return _load()


def _prepare_tmp(tmp_path: Path, brc) -> Path:
    pdir = tmp_path / "experiments" / "protocols"
    pdir.mkdir(parents=True)
    for fn in ("smoke.yaml", "tier_a.yaml"):
        shutil.copy2(ROOT / "experiments" / "protocols" / fn, pdir / fn)
    return tmp_path


def test_render_and_verify_sync_and_tamper_detection(brc, tmp_path: Path) -> None:
    root = _prepare_tmp(tmp_path, brc)
    names = ("smoke.yaml", "tier_a.yaml")
    manifest = brc.build_manifest(root, protocol_files=names, env_info=TINY_ENV)
    # 确定性：同输入两次构建一致
    assert manifest == brc.build_manifest(root, protocol_files=names, env_info=TINY_ENV)

    tex = brc.render_appendix_tex(manifest)
    block = brc.render_markdown_block(manifest)

    # 每个命令与完整 64 位哈希必须同时出现在 LaTeX 附录和 Markdown 块中
    for entry in manifest["protocols"]:
        # 逐 32 位半段校验（tex 会拆成两行 \shortstack）
        assert entry["sha256"][:32] in tex and entry["sha256"][32:] in tex
        assert entry["sha256"] in block
    for cmd in manifest["commands"]:
        tex_unesc = (tex.replace(r"\allowbreak{}", "").replace(r"\allowbreak", "").replace(r"\_", "_").replace(r"\{", "{")
                         .replace(r"\}", "}").replace(r"\&", "&").replace(r"\%", "%").replace(r"\$", "$"))
        assert cmd["run"] in tex_unesc and cmd["run"] in block

    # 写入临时文件后 verify_sync 通过
    manifest_path = root / "results" / "tables" / "repro_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    tex_path = root / "paper" / "cas-dc" / "repro_appendix.tex"
    tex_path.parent.mkdir(parents=True)
    md_path = root / "docs" / "reproducibility.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_path.write_text(brc.dumps_manifest(manifest), encoding="utf-8")
    tex_path.write_text(tex, encoding="utf-8")
    md_path.write_text("# 复现指南\n\n" + brc.wrap_markdown_block(block) + "\n\n## 其他\n", encoding="utf-8")

    rep = brc.verify_sync(
        root, manifest_path=manifest_path, tex_path=tex_path, md_path=md_path,
        protocol_files=names, require_env_current=False,
    )
    assert rep["ok"] is True and rep["n_protocols"] == 2 and rep["n_commands"] == len(manifest["commands"])

    # 篡改 Markdown 标记块内容 -> 报错
    md_path.write_text(md_path.read_text(encoding="utf-8").replace("smoke", "tampered", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="reproducibility.md"):
        brc.verify_sync(
            root, manifest_path=manifest_path, tex_path=tex_path, md_path=md_path,
            protocol_files=names, require_env_current=False,
        )

    # 恢复 md，篡改 YAML 协议种子（哈希变化）-> 报错
    md_path.write_text("# 复现指南\n\n" + brc.wrap_markdown_block(block) + "\n\n## 其他\n", encoding="utf-8")
    yml = root / "experiments" / "protocols" / "tier_a.yaml"
    yml.write_text(yml.read_text(encoding="utf-8").replace("train_seeds: [0, 1]", "train_seeds: [0, 2]"), encoding="utf-8")
    with pytest.raises(ValueError, match="协议"):
        brc.verify_sync(
            root, manifest_path=manifest_path, tex_path=tex_path, md_path=md_path,
            protocol_files=names, require_env_current=False,
        )


def test_repo_repro_checklist_sync_and_hashes_present(brc) -> None:
    rep = brc.verify_sync(ROOT)
    assert rep["ok"] is True and rep["n_protocols"] >= 12

    from bluesky_pettingzoo.config.protocol import load_protocol

    tex = (ROOT / "paper" / "cas-dc" / "repro_appendix.tex").read_text(encoding="utf-8")
    md = (ROOT / "docs" / "reproducibility.md").read_text(encoding="utf-8")
    for fn in ("tier_a.yaml", "e4_real.yaml", "e8c_fake.yaml"):
        sha = load_protocol(ROOT / "experiments" / "protocols" / fn).sha256()
        assert sha[:32] in tex and sha[32:] in tex
        assert sha in md


def test_appendix_has_required_sections_and_appendix_input(brc) -> None:
    main_tex = (ROOT / "paper" / "cas-dc" / "main.tex").read_text(encoding="utf-8")
    assert r"\input{repro_appendix.tex}" in main_tex
    ap = (ROOT / "paper" / "cas-dc" / "repro_appendix.tex").read_text(encoding="utf-8")
    for kw in ("SHA-256", "种子", "命令", "硬件", "依赖"):
        assert kw in ap, f"附录缺少要素: {kw}"
