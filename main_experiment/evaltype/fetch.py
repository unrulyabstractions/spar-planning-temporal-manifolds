"""Download a Hugging Face model's files from its ModelScope copy, verified against Hugging Face's own hashes.

    python fetch.py google/gemma-4-31B-it /workspace/models/gemma-4-31B-it

Why (2026-12-04): from the Czech vast.ai hosts, Hugging Face's CDN fell to 0.03-1 MB/s per stream (xet: nothing)
while other servers gave 100 MB/s; ModelScope hosts the same repos under the same names. Every file kept is checked:
a weight file's sha256 must equal Hugging Face's LFS sha256, a small file's git blob id must equal Hugging Face's.
A small file that differs (or is missing on ModelScope) is taken from Hugging Face itself; a weight file that differs
is an error. Large files download as parallel byte ranges.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

KEEP = ("*.json", "*.safetensors", "*.model", "*.jinja", "*.txt", "*.tiktoken")
SKIP = ("consolidated*", "original/*")
CHUNK = 512 * 2 ** 20
WORKERS = 12


def wanted(name):
    return any(fnmatch(name, p) for p in KEEP) and not any(fnmatch(name, p) for p in SKIP)


def git_blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def hf_files(repo):
    """{path: (size, lfs sha256 or None, git blob id)} from Hugging Face's metadata (small requests)."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    return {s.rfilename: (s.size, s.lfs.sha256 if s.lfs else None, s.blob_id)
            for s in info.siblings if wanted(s.rfilename)}


def ms_url(repo, path):
    return f"https://modelscope.cn/models/{repo}/resolve/master/{path}"


def get_range(url, start, end, retries=8):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except OSError as e:
            print(f"  retry {attempt + 1} {url.rsplit('/', 1)[-1]} [{start}]: {e}", flush=True)
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"failed: {url} bytes {start}-{end}")


def download_large(pool, url, dest, size):
    """Parallel byte ranges into a preallocated file."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        f.truncate(size)
    fd = os.open(tmp, os.O_WRONLY)

    def piece(start):
        os.pwrite(fd, get_range(url, start, min(start + CHUNK, size) - 1), start)

    try:
        list(pool.map(piece, range(0, size, CHUNK)))
    finally:
        os.close(fd)
    return tmp


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 * 2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("dest")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    t0, total = time.time(), 0
    files = hf_files(args.repo)
    from_hf = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for path, (size, sha256, blob_id) in sorted(files.items(), key=lambda kv: kv[1][0]):
            out = dest / path
            out.parent.mkdir(parents=True, exist_ok=True)
            url = ms_url(args.repo, path)
            if sha256 is None:                                # a small git file: check its git blob id
                try:
                    data = get_range(url, 0, size - 1, retries=2) if size else b""
                except RuntimeError:
                    data = None
                if data is None or git_blob_id(data) != blob_id:
                    from_hf.append(path)
                    continue
                out.write_bytes(data)
            else:
                tmp = download_large(pool, url, out, size)
                got = sha256_file(tmp)
                if got != sha256:
                    raise SystemExit(f"{args.repo}/{path}: ModelScope sha256 {got} != Hugging Face {sha256}")
                tmp.rename(out)
                total += size
                print(f"  {path}: {size / 1e9:.1f} GB verified, {total / 1e6 / (time.time() - t0):.0f} MB/s so far",
                      flush=True)
    if from_hf:
        from huggingface_hub import hf_hub_download
        for path in from_hf:
            hf_hub_download(args.repo, path, local_dir=dest)
        print(f"  from Hugging Face (absent or different on ModelScope): {from_hf}", flush=True)
    (dest / "fetched_from.json").write_text(json.dumps({"repo": args.repo, "weights": "modelscope, sha256-verified",
                                                         "small_files_from_hf": from_hf}))
    print(f"{args.repo}: {len(files)} files, {total / 1e9:.1f} GB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
