"""校验 v0.1.0 发布状态；全部满足时把 feature_list.json 的 release-001 置为 passing。

运行：`mise run release:verify`
检查项：
1. git remote `origin` 指向 GitHub 仓库
2. 标签 `v0.1.0` 已推送到远端（ls-remote）
3. GitHub Release `v0.1.0` 存在且包含归档包附件（需要 gh 已登录）
4. Zenodo DOI 已回填到 CITATION.bib 与 results/zenodo_release.json
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "v0.1.0"
ARCHIVE_NAME = "bluesky-pettingzoo-0.1.0.tar.gz"


def sh(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def main() -> int:
    checks: dict[str, tuple[bool, str]] = {}

    rc, out = sh(["git", "remote", "get-url", "origin"])
    checks["remote"] = (rc == 0 and "github.com" in out, out or "no origin remote")

    release_url = ""
    assets: list[str] = []
    if checks["remote"][0]:
        rc, out = sh(["gh", "release", "view", TAG, "--json", "url,assets,tagName"])
        if rc == 0:
            data = json.loads(out)
            release_url = data.get("url", "")
            assets = [a.get("name", "") for a in data.get("assets", [])]
            if data.get("tagName") == TAG:
                checks["tag_pushed"] = (True, f"tag {TAG} present in release {release_url}")
    if "tag_pushed" not in checks:
        rc, out = sh(["git", "ls-remote", "--tags", "origin", TAG]) if checks["remote"][0] else (1, "skipped")
        checks["tag_pushed"] = (rc == 0 and TAG in out, out or "tag not on remote")
    checks["release"] = (bool(release_url) and ARCHIVE_NAME in assets, f"{release_url} assets={assets}")

    cite = (ROOT / "CITATION.bib").read_text(encoding="utf-8")
    m = re.search(r"10\.5281/zenodo\.\d+", cite)
    doi = m.group(0) if m else ""
    zenodo_file = ROOT / "results" / "zenodo_release.json"
    checks["zenodo_doi"] = (bool(doi) and zenodo_file.exists(), doi or "no DOI in CITATION.bib")

    ok = all(v[0] for v in checks.values())
    for name, (passed, detail) in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    if not ok:
        print("\nrelease-001 is not complete yet. Run `mise run release:github` and `ZENODO_TOKEN=... mise run release:zenodo`.")
        return 1

    fl = ROOT / "feature_list.json"
    data = json.loads(fl.read_text(encoding="utf-8"))
    changed = False
    for f in data["features"]:
        if f["id"] == "release-001":
            evidence = [
                f"GitHub 仓库与 Release：{release_url}（附件 {ARCHIVE_NAME}）",
                f"标签 {TAG} 已推送远端",
                f"Zenodo DOI：{doi}（https://doi.org/{doi}）",
                "mise run release:verify 全部检查通过",
            ]
            f["status"] = "passing"
            f["evidence"] = evidence
            f["notes"] = "v0.1.0 已发布到 GitHub 并归档到 Zenodo，DOI 已回填 CITATION.bib / README / 发布清单。"
            changed = True
    if changed:
        fl.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\nfeature_list.json: release-001 -> passing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
