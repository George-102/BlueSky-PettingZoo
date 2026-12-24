"""将指定版本归档包发布到 Zenodo，回填 DOI 到 CITATION.bib / README / 发布清单。

需要环境变量 ZENODO_TOKEN（Zenodo personal access token，权限 deposit:write）。
    ZENODO_TOKEN=... mise run release:zenodo
    ZENODO_TOKEN=... uv run python scripts/zenodo_release.py --dry-run   # 仅校验 token 与元数据
    ZENODO_TOKEN=... uv run python scripts/zenodo_release.py --version 0.2.0

发布不可撤销（DOI 永久有效）；脚本在 publish 成功后自动回填 DOI。
版本 > 0.1.0 时，若 results/zenodo_release.json 存在则用其 deposition_id 作为概念 DOI 创建新版本，
不覆盖 v0.1.0 的归档、DOI 与结果文件。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

from release_common import (
    ROOT,
    add_version_arg,
    archive_name,
    zenodo_result_path,
)
from release_common import tag as version_tag

BASE = "https://zenodo.org/api"
REPO_URL = "https://github.com/George-102/BlueSky-PettingZoo"


def build_metadata(version: str) -> dict:
    return {
        "metadata": {
            "title": "BlueSky-PettingZoo: An Aircraft-Centric Multi-Agent ATM Simulation Platform on BlueSky",
            "upload_type": "software",
            "description": (
                "PettingZoo Parallel API compliant multi-agent air traffic management environment built on "
                "bluesky-simulator 1.1.1. Provides dynamic aircraft agents, multi-rate synchronous decisions, "
                "configurable observation/action/reward/termination components, Crossing/Merging/Dense scenarios, "
                "Random/Rule-based baselines, IPPO/MAPPO trainers, recording/replay and reproducible evaluation "
                "experiments (E1-E12), an aircraft-centric CAS-dc paper with macro-verified numbers, and a "
                "one-command CPU-only reproduction pipeline."
            ),
            "creators": [{"name": "BlueSky-PettingZoo Contributors"}],
            "license": "GPL-3.0-or-later",
            "version": version,
            "keywords": [
                "air traffic management",
                "multi-agent reinforcement learning",
                "PettingZoo",
                "BlueSky",
                "IPPO",
                "MAPPO",
                "simulation",
            ],
            "access_right": "open",
            "related_identifiers": [
                {"identifier": REPO_URL, "relation": "isSupplementTo", "resource_type": "software"},
                {"identifier": "https://github.com/OpenATMorg/BlueSky", "relation": "isDerivedFrom", "resource_type": "software"},
            ],
        }
    }


def call(method: str, url: str, token: str, payload: object | None = None, raw: bool = False) -> tuple[int, dict]:
    headers = {"Authorization": f"Bearer {token}"}
    body: bytes | None = None
    if payload is not None:
        if raw:
            assert isinstance(payload, bytes)
            body = payload
            headers["Content-Type"] = "application/octet-stream"
        else:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()
        return resp.status, (json.loads(raw.decode("utf-8")) if raw.strip() else {})


def inherited_file_ids(dep: dict, keep_name: str) -> list[str]:
    """新版本草稿会继承旧版文件；返回需删除的旧文件 id（保留本次归档）。"""
    ids: list[str] = []
    for item in dep.get("files") or []:
        name = item.get("key") or item.get("filename")
        if name != keep_name and item.get("id"):
            ids.append(str(item["id"]))
    return ids


def backfill_doi(doi: str, version: str, root: pathlib.Path | None = None) -> None:
    base = root or ROOT
    url = f"https://doi.org/{doi}"
    cite = base / "CITATION.bib"
    text = cite.read_text(encoding="utf-8")
    if version == "0.1.0":
        if "doi" not in text:
            text = text.replace(
                "  note         = {",
                f"  doi          = {{{doi}}},\n  url          = {{{url}}},\n  note         = {{",
            )
            cite.write_text(text, encoding="utf-8")
    else:
        key = f"bluesky_pettingzoo_{version.replace('.', '_')}"
        if doi not in text:
            entry = (
                f"\n@software{{{key},\n"
                f"  title        = {{BlueSky-PettingZoo: An Aircraft-Centric Multi-Agent ATM Simulation Platform on BlueSky}},\n"
                f"  author       = {{BlueSky-PettingZoo Contributors}},\n"
                f"  year         = {{2026}},\n"
                f"  version      = {{{version}}},\n"
                f"  license      = {{GPL-3.0-or-later}},\n"
                f"  doi          = {{{doi}}},\n"
                f"  url          = {{{url}}},\n"
                f"  note         = {{Real-engine MARL benchmark, formal E12 ablation and CPU-only reproduction pipeline}}\n"
                f"}}\n"
            )
            cite.write_text(text.rstrip() + entry, encoding="utf-8")

    readme = base / "README.md"
    text = readme.read_text(encoding="utf-8")
    line = f"- Zenodo DOI：[{doi}]({url})" if version == "0.1.0" else f"- v{version} Zenodo DOI：[{doi}]({url})"
    if line not in text:
        if version == "0.1.0" and "Zenodo DOI" in text:
            pass
        else:
            text = text.replace(
                "- 发布清单与复现步骤：[docs/release_checklist.md](docs/release_checklist.md)",
                f"- 发布清单与复现步骤：[docs/release_checklist.md](docs/release_checklist.md)\n{line}",
            )
            readme.write_text(text, encoding="utf-8")

    doi_file = base / "docs" / "zenodo_doi.txt"
    existing = doi_file.read_text(encoding="utf-8") if doi_file.exists() else ""
    if doi not in existing:
        prefix = existing.rstrip() + "\n" if existing.rstrip() else ""
        doi_file.write_text(prefix + f"{doi}\n{url}\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="仅校验 token 并打印元数据")
    parser.add_argument("--no-backfill", action="store_true")
    add_version_arg(parser)
    args = parser.parse_args(argv)
    version = args.version
    metadata = build_metadata(version)
    archive = ROOT / "dist" / archive_name(version)
    result_path = zenodo_result_path(version)

    token = os.environ.get("ZENODO_TOKEN", "").strip()
    if not token:
        token_file = ROOT / ".zenodo_token"
        if token_file.exists():
            token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        print("ZENODO_TOKEN is not set", file=sys.stderr)
        return 1
    if args.dry_run:
        status, data = call("GET", f"{BASE}/deposit/depositions?size=1", token)
        count = data.get("hits", {}).get("total") if isinstance(data, dict) else len(data)
        print(f"token ok (HTTP {status}), existing depositions: {count}")
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return 0
    if not archive.exists():
        print(f"missing {archive}; run `mise run release:archive` first", file=sys.stderr)
        return 1

    prev = zenodo_result_path("0.1.0")
    prev_id = None
    if version != "0.1.0" and prev.exists():
        prev_id = json.loads(prev.read_text(encoding="utf-8")).get("deposition_id")
    try:
        if prev_id is not None:
            try:
                _, latest = call("POST", f"{BASE}/deposit/depositions/{prev_id}/actions/newversion", token, {})
            except urllib.error.HTTPError as exc:
                # 已有未发布的新版本草稿时复用它（Zenodo 对重复 newversion 返回 400）
                if exc.code not in (400, 409):
                    raise
                _, parent = call("GET", f"{BASE}/deposit/depositions/{prev_id}", token)
                draft_url = (parent.get("links") or {}).get("latest_draft")
                if not draft_url:
                    raise
                latest = call("GET", draft_url, token)[1]
            draft_url = (latest.get("links") or {}).get("latest_draft")
            dep = call("GET", draft_url, token)[1] if draft_url else latest
            dep_id = dep["id"]
            call("PUT", f"{BASE}/deposit/depositions/{dep_id}", token, metadata)
            print("created/reused new version draft of deposition", prev_id, "->", dep_id)
            inherited = inherited_file_ids(dep, archive.name)
            for fid in inherited:
                call("DELETE", f"{BASE}/deposit/depositions/{dep_id}/files/{fid}", token)
            print("removed inherited files from draft:", len(inherited))
        else:
            _, dep = call("POST", f"{BASE}/deposit/depositions", token, metadata)
            dep_id = dep["id"]
            print("deposition created:", dep_id)
        _, up = call("PUT", f"{dep['links']['bucket']}/{archive.name}", token, archive.read_bytes(), raw=True)
        print("uploaded:", up.get("filename"), up.get("filesize"))
        _, pub = call("POST", f"{BASE}/deposit/depositions/{dep_id}/actions/publish", token, {})
    except urllib.error.HTTPError as exc:
        print("zenodo publish failed:", exc.code, exc.read()[:500], file=sys.stderr)
        return 1

    doi = pub.get("doi") or pub.get("metadata", {}).get("doi", "")
    html = pub.get("links", {}).get("html", "")
    print(f"published DOI: {doi}  {html}")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps({"doi": doi, "url": html, "deposition_id": dep_id, "archive": archive.name, "version": version}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if doi and not args.no_backfill:
        backfill_doi(doi, version)
        print(f"DOI backfilled for {version_tag(version)} into CITATION.bib, README.md, docs/zenodo_doi.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
