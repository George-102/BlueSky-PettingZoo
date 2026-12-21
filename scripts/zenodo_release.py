"""将 v0.1.0 归档包发布到 Zenodo，回填 DOI 到 CITATION.bib / README / 发布清单。

需要环境变量 ZENODO_TOKEN（Zenodo personal access token，权限 deposit:write）。
    ZENODO_TOKEN=... mise run release:zenodo
    ZENODO_TOKEN=... uv run python scripts/zenodo_release.py --dry-run   # 仅校验 token 与元数据

发布不可撤销（DOI 永久有效）；脚本在 publish 成功后自动回填 DOI。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "https://zenodo.org/api"
VERSION = "0.1.0"
TAG = f"v{VERSION}"
ARCHIVE = ROOT / "dist" / f"bluesky-pettingzoo-{VERSION}.tar.gz"
REPO_URL = "https://github.com/George-102/BlueSky-PettingZoo"

METADATA = {
    "metadata": {
        "title": "BlueSky-PettingZoo: An Aircraft-Centric Multi-Agent ATM Simulation Platform on BlueSky",
        "upload_type": "software",
        "description": (
            "PettingZoo Parallel API compliant multi-agent air traffic management environment built on "
            "bluesky-simulator 1.1.1. Provides dynamic aircraft agents, multi-rate synchronous decisions, "
            "configurable observation/action/reward/termination components, Crossing/Merging/Dense scenarios, "
            "Random/Rule-based baselines, IPPO/MAPPO trainers, recording/replay and reproducible evaluation "
            "experiments (E1-E5)."
        ),
        "creators": [{"name": "BlueSky-PettingZoo Contributors"}],
        "license": "GPL-3.0-or-later",
        "version": VERSION,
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
    body = None
    if payload is not None:
        if raw:
            body = payload  # type: ignore[assignment]
            headers["Content-Type"] = "application/octet-stream"
        else:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.status, json.load(resp)


def backfill_doi(doi: str) -> None:
    url = f"https://doi.org/{doi}"
    cite = ROOT / "CITATION.bib"
    text = cite.read_text(encoding="utf-8")
    if "doi" not in text:
        text = text.replace(
            "  note         = {",
            f"  doi          = {{{doi}}},\n  url          = {{{url}}},\n  note         = {{",
        )
        cite.write_text(text, encoding="utf-8")

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    line = f"- Zenodo DOI：[{doi}]({url})"
    if "Zenodo DOI" not in text:
        text = text.replace(
            "- 发布清单与复现步骤：[docs/release_checklist.md](docs/release_checklist.md)",
            f"- 发布清单与复现步骤：[docs/release_checklist.md](docs/release_checklist.md)\n{line}",
        )
        readme.write_text(text, encoding="utf-8")

    checklist = ROOT / "docs" / "release_checklist.md"
    text = checklist.read_text(encoding="utf-8")
    if "Zenodo DOI" not in text:
        text = text.replace(
            "## 4. 已知外部阻塞",
            f"## 3.1 归档结果\n\n- Zenodo DOI：{doi}（{url}）\n\n## 4. 已知外部阻塞",
        )
        checklist.write_text(text, encoding="utf-8")

    (ROOT / "docs" / "zenodo_doi.txt").write_text(f"{doi}\n{url}\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="仅校验 token 并打印元数据")
    parser.add_argument("--no-backfill", action="store_true")
    args = parser.parse_args()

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
        print(json.dumps(METADATA, ensure_ascii=False, indent=2))
        return 0
    if not ARCHIVE.exists():
        print(f"missing {ARCHIVE}; run `mise run release:archive` first", file=sys.stderr)
        return 1

    try:
        _, dep = call("POST", f"{BASE}/deposit/depositions", token, METADATA)
    except urllib.error.HTTPError as exc:
        print("create deposition failed:", exc.code, exc.read()[:500], file=sys.stderr)
        return 1
    dep_id = dep["id"]
    print("deposition created:", dep_id)
    try:
        _, up = call("PUT", f"{dep['links']['bucket']}/{ARCHIVE.name}", token, ARCHIVE.read_bytes(), raw=True)
        print("uploaded:", up.get("filename"), up.get("filesize"))
        _, pub = call("POST", f"{BASE}/deposit/depositions/{dep_id}/actions/publish", token, {})
    except urllib.error.HTTPError as exc:
        print("publish failed:", exc.code, exc.read()[:500], file=sys.stderr)
        print(f"draft deposition {dep_id} kept; fix and retry or publish from the Zenodo web UI", file=sys.stderr)
        return 1

    doi = pub.get("doi") or pub.get("metadata", {}).get("doi", "")
    html = pub.get("links", {}).get("html", "")
    print(f"published DOI: {doi}  {html}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "zenodo_release.json").write_text(
        json.dumps({"doi": doi, "url": html, "deposition_id": dep_id, "archive": str(ARCHIVE.name)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if doi and not args.no_backfill:
        backfill_doi(doi)
        print("DOI backfilled into CITATION.bib, README.md, docs/release_checklist.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
