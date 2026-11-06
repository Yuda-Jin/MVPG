"""Fetch pinned public inference weights onto the data disk, with resume/hash checks.

No authentication is used. Optimizer, RNG and intermediate checkpoints are not
downloaded. A ready release manifest is written only after every selected file
has passed its size and (when published by the Hub) LFS SHA256 check.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import time

import requests


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def quarantine_partial(path):
    """Preserve a corrupt download for diagnosis while permitting a fresh retry."""
    path = Path(path)
    return path.replace(path.with_name(f"{path.name}.quarantine-{time.time_ns()}"))


def selected_file(name, kind):
    if PurePosixPath(name).name != name:
        return False
    small = {"README.md", "config.json", "generation_config.json", "adapter_config.json",
             "tokenizer.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "added_tokens.json", "preprocessor_config.json"}
    if name in small:
        return True
    if kind == "lora":
        return name in {"adapter_model.bin", "adapter_model.safetensors", "non_lora_trainables.bin"}
    return bool(re.fullmatch(r"(?:model(?:-\d+-of-\d+)?\.safetensors|model\.safetensors\.index\.json|"
                             r"pytorch_model(?:-\d+-of-\d+)?\.bin|pytorch_model\.bin\.index\.json)", name))


def remote_tree(entry, hosts):
    failures = []
    for host in hosts:
        url = f"{host.rstrip('/')}/api/models/{entry['repository']}/tree/{entry['revision']}"
        try:
            response = requests.get(url, params={"recursive": "true", "expand": "false"}, timeout=(8, 25))
            response.raise_for_status()
            tree = response.json()
            if not isinstance(tree, list):
                raise ValueError("Hub tree is not a file list")
            if response.links.get("next"):
                raise ValueError("Paginated Hub tree needs explicit handling")
            return host.rstrip("/"), tree
        except (requests.RequestException, ValueError) as exc:
            failures.append(f"{host}: {type(exc).__name__}")
    raise RuntimeError("Public model metadata unavailable: " + "; ".join(failures))


def fetch(entry, host, item, root):
    name = item["path"]
    destination = root / name
    partial = root / (name + ".partial")
    size = item["size"]
    expected = (item.get("lfs") or {}).get("oid")
    if expected and not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Invalid published LFS digest")
    if destination.is_file() and destination.stat().st_size == size:
        actual = digest(destination)
        if expected is None or actual == expected:
            return name, {"size": size, "sha256": actual, "published_lfs_sha256": expected}
    if destination.exists():
        raise ValueError(f"Existing completed file fails verification: {destination}")
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                quarantine_partial(partial)
                offset = 0
            if offset < size:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                url = f"{host}/{entry['repository']}/resolve/{entry['revision']}/{name}"
                with requests.get(url, params={"download": "true", "mvpg_retry": str(attempt)},
                                  headers=headers, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        content_range = response.headers.get("Content-Range", "")
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                        if (not match or int(match[1]) != offset or int(match[3]) != size
                                or not offset <= int(match[2]) < size):
                            raise ValueError("Download resumed from an incorrect offset")
                        mode = "ab" if offset else "wb"
                    else:
                        mode = "wb"
                    written = offset if mode == "ab" else 0
                    with partial.open(mode) as stream:
                        for block in response.iter_content(8 * 1024 * 1024):
                            if block:
                                if written + len(block) > size:
                                    raise ValueError("Download exceeds published size")
                                stream.write(block)
                                written += len(block)
            if partial.stat().st_size != size:
                raise ValueError("Downloaded size differs from published size")
            actual = digest(partial)
            if expected is not None and actual != expected:
                quarantine_partial(partial)
                raise ValueError("Downloaded SHA256 differs from published LFS digest")
            partial.replace(destination)
            return name, {"size": size, "sha256": actual, "published_lfs_sha256": expected}
        except (requests.RequestException, OSError, ValueError):
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("Unreachable download state")


def download(entry, cache_root, output_dir, hosts):
    if entry.get("format") not in {"lora", "full"} or not re.fullmatch(r"[0-9a-f]{40}", entry.get("revision", "")):
        raise ValueError("Release needs a supported format and exact 40-character Hub revision")
    root = cache_root / entry["repository"].replace("/", "--") / entry["revision"]
    root.mkdir(parents=True, exist_ok=True)
    host, tree = remote_tree(entry, hosts)
    items = [item for item in tree if item.get("type") == "file" and selected_file(item["path"], entry["format"])]
    names = {item["path"] for item in items}
    if entry["format"] == "lora":
        if "adapter_config.json" not in names or not names & {"adapter_model.bin", "adapter_model.safetensors"}:
            raise ValueError("Published LoRA release lacks adapter configuration or weights")
    elif "config.json" not in names or not any(name.endswith((".safetensors", ".bin")) for name in names):
        raise ValueError("Published full release lacks configuration or weights")
    remaining = sum(max(0, item["size"] - max((root / item["path"]).stat().st_size if (root / item["path"]).exists() else 0,
                                              (root / (item["path"] + ".partial")).stat().st_size if (root / (item["path"] + ".partial")).exists() else 0))
                    for item in items)
    if shutil.disk_usage(root).free < remaining + 2 * 1024 ** 3:
        raise ValueError("Insufficient cache disk space, including 2 GiB headroom")
    state = dict(schema="mvpg_public_release_download_v1", status="downloading", **entry,
                 local_dir=str(root.resolve()), transport_endpoint=host,
                 selected_files={item["path"]: item["size"] for item in items})
    dump(output_dir / "download_status.json", state)
    dump(output_dir / "published_file_tree.json", tree)
    with ThreadPoolExecutor(max_workers=3) as executor:
        files = dict(executor.map(lambda item: fetch(entry, host, item, root), items))
    manifest = dict(schema="mvpg_official_release_v1", **entry, local_dir=str(root.resolve()), files=files,
                    transport_endpoint=host, downloaded_at_unix=time.time(),
                    evaluation_mode="official_checkpoint_reevaluation_not_retrained")
    dump(output_dir / "release_manifest.json", manifest)
    dump(output_dir / "download_status.json", dict(state, status="ready", files=files))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path(__file__).with_name("released_baselines.json"))
    parser.add_argument("--method", required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", help="Public download endpoints; no tokens are sent")
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    entries = [entry for entry in catalog["entries"] if entry["method"] == args.method]
    if len(entries) != 1:
        parser.error("Choose exactly one method from the pinned catalog")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = download(entries[0], args.cache_root.resolve(), args.output_dir.resolve(),
                          args.endpoint or ["https://huggingface.co", "https://hf-mirror.com"])
    except Exception as exc:
        dump(args.output_dir / "download_error.json", {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        raise
    print(json.dumps({"status": "ready", "method": result["method"],
                      "manifest": str(args.output_dir / "release_manifest.json"), "bytes": sum(i["size"] for i in result["files"].values())}))


if __name__ == "__main__":
    main()
