"""Download required open-source models and Windows Vulkan runtime via Chinese mirrors.

Uses direct domestic mirrors (ModelScope, HF-Mirror, gh-proxy) and clears proxy
environment variables so downloads do not consume VPN traffic.

Usage:
    python scripts/download_models_cn.py --all
    python scripts/download_models_cn.py --sbert --llm
    python scripts/download_models_cn.py --llm --llm-size 3b
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Direct verified Chinese mirror endpoints
LLM_URLS = {
    "7b": (
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "https://hf-mirror.com/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    ),
    "3b": (
        "qwen2.5-3b-instruct-q4_k_m.gguf",
        "https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/master/qwen2.5-3b-instruct-q4_k_m.gguf",
    ),
}

SBERT_BASE = "https://modelscope.cn/models/sentence-transformers/paraphrase-multilingual-mpnet-base-v2/resolve/master"
SBERT_MINIMAL_FILES = [
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "1_Pooling/config.json",
    "model.safetensors",
]

LLAMA_VULKAN_ZIP_URL = (
    "https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/"
    "b12776/llama-b12776-bin-win-vulkan-x64.zip"
)


def _clear_proxies() -> None:
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)


def download_file_with_resume(url: str, dest: Path) -> None:
    """Download a file with HTTP Range resume support and progress output."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] Already downloaded: {dest} ({dest.stat().st_size / 1048576:.1f} MB)")
        return

    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    print(f"[GET ] {dest.name} <- {url}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        is_partial = resp.status == 206
        mode = "ab" if is_partial else "wb"
        downloaded = existing if is_partial else 0
        total_header = resp.headers.get("Content-Length")
        total_bytes = (int(total_header) + downloaded) if total_header and total_header.isdigit() else 0

        with part.open(mode) as handle:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = 100.0 * downloaded / total_bytes
                    sys.stdout.write(
                        f"\r       {downloaded / 1048576:7.1f} / {total_bytes / 1048576:7.1f} MB ({pct:5.1f}%)"
                    )
                    sys.stdout.flush()
    print()
    part.replace(dest)
    print(f"[DONE] Saved {dest}")


def download_sbert(models_root: Path) -> None:
    """Download only the minimal 1.05 GB safetensors + tokenizer files for SBERT."""
    target_dir = models_root / "embeddings" / "paraphrase-multilingual-mpnet-base-v2"
    for rel_path in SBERT_MINIMAL_FILES:
        download_file_with_resume(f"{SBERT_BASE}/{rel_path}", target_dir / rel_path)


def download_llm(models_root: Path, size: str) -> None:
    """Download the quantized Qwen2.5 GGUF model."""
    fname, url = LLM_URLS[size]
    download_file_with_resume(url, models_root / "llm" / fname)


def download_llama_vulkan(runtime_root: Path) -> None:
    """Download and extract llama.cpp Windows Vulkan binary (works on Intel/AMD/NVIDIA GPUs)."""
    zip_path = runtime_root / "llama-b12776-bin-win-vulkan-x64.zip"
    extract_dir = runtime_root / "llama_cpp"
    download_file_with_resume(LLAMA_VULKAN_ZIP_URL, zip_path)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print(f"[DONE] Extracted llama.cpp Vulkan binaries to {extract_dir}")


def parse_args() -> argparse.Namespace:
    """Parse CLI flags."""
    parser = argparse.ArgumentParser(description="Download local models from Chinese mirrors.")
    parser.add_argument("--all", action="store_true", help="Download LLM, SBERT, and Windows Vulkan runtime.")
    parser.add_argument("--llm", action="store_true", help="Download Stage-1 GGUF LLM.")
    parser.add_argument("--llm-size", choices=("7b", "3b"), default="7b", help="Qwen2.5 size (default: 7b).")
    parser.add_argument("--sbert", action="store_true", help="Download Stage-2 minimal SBERT (~1.05 GB).")
    parser.add_argument("--runtime", action="store_true", help="Download Windows Vulkan llama.cpp runtime.")
    return parser.parse_args()


def main() -> int:
    """Execute selected mirror downloads."""
    args = parse_args()
    _clear_proxies()
    if not (args.all or args.llm or args.sbert or args.runtime):
        print("Specify at least one flag: --all, --llm, --sbert, or --runtime.")
        return 1

    models_root = REPO_ROOT / "models"
    runtime_root = REPO_ROOT / "runtime"
    if args.all or args.sbert:
        download_sbert(models_root)
    if args.all or args.llm:
        download_llm(models_root, args.llm_size)
    if args.all or args.runtime:
        download_llama_vulkan(runtime_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
