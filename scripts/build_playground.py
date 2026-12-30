#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Additional Terms: see LICENSE-ADDITIONAL_TERMS-zh-CN.md
"""Assemble the static playground from locked, public model release bundles."""
from __future__ import annotations
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPO = "CyberNova2333/frameflow"
DOMAIN = "frameflow.cbnv.me"
NOTICE = ("LICENSE", "LICENSE-ADDITIONAL_TERMS-zh-CN.md",
          "LICENSE-ADDITIONAL_TERMS-en.md", "IMPLEMENTATION-GUIDE.zh-en.md",
          "ASSETS_LICENSES.md")
MODEL_FILES = ("graph.json", "model.json", "model.bin", "DATA_PROVENANCE.json", *NOTICE)
ARCHIVE_FILES = {*MODEL_FILES, "metrics.jsonl"}
# GameFI weights are temporarily suspended from distribution and excluded here.
IDS = {
    "gamesr-sr_lite": ("sr", "GameSR-Lite", "sr-weights-v0.1.0"),
    "gamesr-sr_std": ("sr", "GameSR-Std", "sr-weights-v0.1.0"),
}
RUNTIME = ("index.js", "loader.js", "pacer.js", "webgpu-backend.js",
           "webgl2-backend.js")
# Only known historical entry pages are retained; this is not a catch-all route.
DOC_REDIRECTS = {
    "docs/index.html": ("zh-CN", "https://docs.cbnv.me/frameflow/docs/"),
    "en/index.html": ("en", "https://docs.cbnv.me/frameflow/en/"),
    "en/docs/index.html": ("en", "https://docs.cbnv.me/frameflow/en/docs/"),
}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_lock(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    require(set(data) == {"schema", "models"} and data["schema"] == 1
            and isinstance(data["models"], list), "invalid model lock")
    result = {}
    for entry in data["models"]:
        require(isinstance(entry, dict) and set(entry) == {
            "id", "task", "label", "tag", "archive", "size", "sha256"
        }, "invalid model lock entry")
        key = entry["id"]
        require(key in IDS and key not in result, "unknown or duplicate model")
        require((entry["task"], entry["label"], entry["tag"]) == IDS[key],
                "model identity mismatch")
        require(entry["archive"] == f"{key}-{entry['tag']}.tar.gz", "invalid archive name")
        require(type(entry["size"]) is int and 0 < entry["size"] <= 8 * 1024**2,
                "invalid archive size")
        require(isinstance(entry["sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]),
                "invalid model digest")
        result[key] = entry
    require(set(result) == set(IDS), "incomplete model set")
    return result

def verify_archive(path, entry):
    require(path.is_file() and not path.is_symlink(), "missing or unsafe model archive")
    require(path.stat().st_size == entry["size"] and digest(path) == entry["sha256"],
            "release archive digest/size mismatch: " + entry["id"])

def fetch_archive(entry, cache):
    path = cache / entry["archive"]
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as td:
            subprocess.run(["gh", "release", "download", entry["tag"],
                            "--repo", REPO, "--pattern", entry["archive"],
                            "--dir", td], check=True, timeout=90)
            candidate = Path(td) / path.name
            verify_archive(candidate, entry)
            candidate.replace(path)
    verify_archive(path, entry)
    return path

def unpack_model(archive, entry, target):
    verify_archive(archive, entry)
    content = {}
    total = 0
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            prefix = entry["id"] + "/"
            require(member.name.startswith(prefix), "archive prefix mismatch")
            name = member.name[len(prefix):]
            require(name in ARCHIVE_FILES and name not in content and member.isfile(),
                    "unexpected archive member")
            require(0 < member.size <= 8 * 1024**2, "archive file too large")
            total += member.size
            require(total <= 16 * 1024**2, "archive expansion exceeds budget")
            with tf.extractfile(member) as f:
                raw = f.read(member.size + 1)
            require(len(raw) == member.size, "truncated model member")
            content[name] = raw
    require(set(MODEL_FILES) <= set(content), "missing weights or licensing/provenance")
    meta = json.loads(content["model.json"])["meta"]
    require(meta.get("model") == entry["label"] and meta.get("task", "interp") == entry["task"],
            "release model identity differs")
    require(meta.get("format_version") == 1, "unsupported model format")
    require(type(meta.get("n_params")) is int and len(content["model.bin"]) == 2 * meta["n_params"],
            "unexpected weight length")
    require(isinstance(json.loads(content["graph.json"]).get("ops"), list), "invalid graph")
    require(isinstance(json.loads(content["DATA_PROVENANCE.json"]), (dict, list)), "invalid provenance")
    target.mkdir(parents=True)
    for name in MODEL_FILES:
        # Raw training media, source archives, and metrics are not part of this site.
        (target / (name + ".txt" if name in NOTICE else name)).write_bytes(content[name])
    return {**entry, "trainStep": meta.get("train_step"), "parameters": meta["n_params"]}

def copy_regular(source, dest):
    require(source.is_file() and not source.is_symlink(), "unexpected source path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)

def write_doc_redirects(site):
    for name, (lang, target) in DOC_REDIRECTS.items():
        title = ("FrameFlow 文档已迁移" if lang == "zh-CN"
                 else "FrameFlow documentation has moved")
        label = "继续阅读文档" if lang == "zh-CN" else "Continue to the documentation"
        page = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<script src="/anti-claude.js" data-anti-claude="1"></script>
<title>{escape(title)}</title>
<link rel="canonical" href="{escape(target, quote=True)}">
<noscript><meta http-equiv="refresh" content="0; url={escape(target, quote=True)}"></noscript>
</head>
<body>
<p>{escape(title)}</p>
<p><a id="destination" href="{escape(target, quote=True)}">{escape(label)}</a></p>
<script>
const target = new URL({json.dumps(target)});
target.search = location.search;
target.hash = location.hash;
document.getElementById("destination").href = target.href;
location.replace(target.href);
</script>
</body>
</html>
"""
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(page)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--test-build", action="store_true",
                        help="allow local uncommitted source for validation; never publish it")
    args = parser.parse_args()
    out = args.out.absolute()
    require(not out.exists() and not out.is_symlink(), "output already exists")
    require(out.parent.is_dir(), "output parent must exist")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(re.fullmatch(r"[a-f0-9]{40}", commit), "missing source SHA")
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--",
                                     "playground", "runtime", "scripts/build_playground.py", *NOTICE],
                                    cwd=ROOT, text=True)
    require(args.test_build or not dirty, "publish only from clean tracked source")
    models = read_lock(ROOT / "playground/models.lock.json")
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".frameflow-site-", dir=out.parent) as tmp:
        site = Path(tmp) / "site"
        site.mkdir()
        for name in ("index.html", "style.css", "app.js", "favicon.svg", "anti-claude.js"):
            copy_regular(ROOT / "playground" / name, site / name)
        for name in RUNTIME:
            copy_regular(ROOT / "runtime" / name, site / "runtime" / name)
        write_doc_redirects(site)
        info = []
        for key, entry in models.items():
            info.append(unpack_model(fetch_archive(entry, cache), entry, site / "models" / key))
        for name in NOTICE:
            copy_regular(ROOT / name, site / "licenses" / (name + ".txt"))
        (site / "demo-info.json").write_text(json.dumps({
            "schema": 1, "mode": "playground", "sourceCommit": None if args.test_build else commit,
            "testBuild": args.test_build, "models": info
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (site / "CNAME").write_text(DOMAIN + "\n", encoding="ascii")
        (site / ".nojekyll").touch()
        (site / "robots.txt").write_text(
            "User-agent: ClaudeBot\nDisallow: /\n\n"
            "User-agent: Claude-SearchBot\nDisallow: /\n\n"
            "User-agent: Claude-User\nDisallow: /\n\n"
            "User-agent: Claude-Web\nDisallow: /\n\n"
            "User-agent: anthropic-ai\nDisallow: /\n\n"
            "User-agent: *\nAllow: /\n",
            encoding="ascii",
        )
        site.rename(out)
    print("Built FrameFlow playground:", out)

if __name__ == "__main__":
    main()
