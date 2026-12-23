"""校验指定版本发布状态；全部满足时把对应 feature 置为 passing。

运行：`mise run release:verify`（版本默认取 pyproject.toml）
检查项：
1. git remote `origin` 指向 GitHub 仓库
2. 标签 <tag> 已推送到远端（ls-remote / gh release）
3. GitHub Release <tag> 存在且包含归档包附件（需要 gh 已登录）
4. Zenodo DOI 已回填到 CITATION.bib 与对应 results/zenodo_release*.json
5. 对 0.2.0 额外检查 v0.1.0 的 tag、归档与 DOI 未改动
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

from release_common import (
    ROOT,
    add_version_arg,
    archive_name,
    zenodo_result_path,
)
from release_common import tag as version_tag


def sh(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    add_version_arg(parser)
    args = parser.parse_args(argv)
    version = args.version
    tag_name = version_tag(version)
    archive = archive_name(version)
    feature_id = "release-001" if version == "0.1.0" else "release-002"
    checks: dict[str, tuple[bool, str]] = {}

    rc, out = sh(["git", "remote", "get-url", "origin"])
    checks["remote"] = (rc == 0 and "github.com" in out, out or "no origin remote")

    release_url = ""
    assets: list[str] = []
    if checks["remote"][0]:
        rc, out = sh(["gh", "release", "view", tag_name, "--json", "url,assets,tagName"])
        if rc == 0:
            data = json.loads(out)
            release_url = data.get("url", "")
            assets = [a.get("name", "") for a in data.get("assets", [])]
            if data.get("tagName") == tag_name:
                checks["tag_pushed"] = (True, f"tag {tag_name} present in release {release_url}")
    if "tag_pushed" not in checks:
        rc, out = sh(["git", "ls-remote", "--tags", "origin", tag_name]) if checks["remote"][0] else (1, "skipped")
        checks["tag_pushed"] = (rc == 0 and tag_name in out, out or "tag not on remote")
    checks["release"] = (bool(release_url) and archive in assets, f"{release_url} assets={assets}")

    cite = (ROOT / "CITATION.bib").read_text(encoding="utf-8")
    zenodo_file = zenodo_result_path(version)
    zdata = json.loads(zenodo_file.read_text(encoding="utf-8")) if zenodo_file.exists() else {}
    doi = str(zdata.get("doi", ""))
    checks["zenodo_doi"] = (
        bool(doi) and bool(re.search(r"10\.5281/zenodo\.\d+", cite)) and doi in cite and zdata.get("archive") == archive,
        f"{doi or 'no DOI in ' + zenodo_file.name}",
    )

    if version != "0.1.0":
        rc, out = sh(["git", "rev-list", "-n1", "v0.1.0"])
        old = zenodo_result_path("0.1.0")
        old_doi = json.loads(old.read_text(encoding="utf-8")).get("doi", "") if old.exists() else ""
        checks["v010_unchanged"] = (
            rc == 0 and out == "391cfce1c4855d32e723b8421e75d880217bbfe5"
            and old_doi == "10.5281/zenodo.25473685"
            and old_doi in cite,
            f"v0.1.0 commit={out or 'missing'} doi={old_doi or 'missing'}",
        )

    ok = all(v[0] for v in checks.values())
    for name, (passed, detail) in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    if not ok:
        print(f"\n{feature_id} ({tag_name}) is not complete yet. Run `mise run release:github` and `ZENODO_TOKEN=... mise run release:zenodo`.")
        return 1

    fl = ROOT / "feature_list.json"
    data = json.loads(fl.read_text(encoding="utf-8"))
    changed = False
    for f in data["features"]:
        if f["id"] == feature_id:
            evidence = [
                f"GitHub 仓库与 Release：{release_url}（附件 {archive}）",
                f"标签 {tag_name} 已推送远端",
                f"Zenodo DOI：{doi}（https://doi.org/{doi}）",
                "mise run release:verify 全部检查通过",
            ]
            f["status"] = "passing"
            f["evidence"] = evidence
            f["notes"] = f"v{version} 已发布到 GitHub 并归档到 Zenodo，DOI 已回填 CITATION.bib / README / docs/zenodo_doi.txt。"
            changed = True
    if changed:
        fl.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nfeature_list.json: {feature_id} -> passing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
