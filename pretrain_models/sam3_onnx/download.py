"""Download ONNX weights for onnx-community/sam3-tracker-ONNX.

Usage:
    python download.py                       # default variant: q4f16, 4 workers
    python download.py fp16                  # pick another variant
    python download.py all                   # download every variant (~5.49 GB)
    python download.py q4f16 --dir W         # custom destination folder W
    python download.py q4f16 --workers 8     # tune concurrency
    python download.py q4f16 --endpoint https://hf-mirror.com  # use a mirror
    python download.py q4f16 --proxy http://127.0.0.1:7890    # explicit proxy

Available variants:
    (base) fp32, bnb4, fp16, int8, q4, q4f16, quantized, uint8
"""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "onnx-community/sam3-tracker-ONNX"


def configure_network(proxy: str | None, endpoint: str | None) -> None:
    """Set proxy / Hub endpoint before any download starts.

    httpx (used by huggingface_hub) reads proxies from the environment, and the
    Windows git install here has a proxy configured only in git config. Mirror
    that into the environment when nothing is already set, so the script just
    works in this setup. Override with --proxy / --endpoint as needed.
    """
    if proxy is None and not (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")):
        try:
            proxy = subprocess.check_output(
                ["git", "config", "--global", "--get", "https.proxy"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            proxy = ""
    if proxy:
        os.environ["HTTPS_PROXY"] = proxy
        os.environ["HTTP_PROXY"] = proxy
        print(f"Using proxy: {proxy}")
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
        print(f"Using HF endpoint: {endpoint}")

SUFFIXES = ["", "_bnb4", "_fp16", "_int8", "_q4", "_q4f16", "_quantized", "_uint8"]
STEMS = ["vision_encoder", "prompt_encoder_mask_decoder"]


def files_for_variant(variant: str) -> list[str]:
    """Return the remote paths for one variant, or all variants when variant='all'."""
    suffixes = SUFFIXES if variant == "all" else ["" if variant in ("base", "fp32") else f"_{variant}"]
    files = []
    for suffix in suffixes:
        for stem in STEMS:
            for ext in (".onnx", ".onnx_data"):
                files.append(f"onnx/{stem}{suffix}{ext}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant",
        nargs="?",
        default="q4f16",
        help="Weight variant to download (default: q4f16). Use 'all' for every variant.",
    )
    parser.add_argument(
        "--dir",
        default=str(Path(__file__).resolve().parent),
        help="Destination directory (default: this script's folder).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent downloads (default: 4).",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        help="HTTP(S) proxy, e.g. http://127.0.0.1:7890 (default: from env or git config).",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Hub endpoint, e.g. https://hf-mirror.com (default: huggingface.co).",
    )
    args = parser.parse_args()

    configure_network(args.proxy, args.endpoint)

    dest = Path(args.dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    files = files_for_variant(args.variant)
    print(f"Repo: {REPO_ID}")
    print(f"Destination: {dest}")
    print(f"Files to download ({len(files)}), workers={args.workers}:")
    for f in files:
        print(f"  - {f}")

    def fetch(remote: str) -> tuple[str, float, str | None]:
        try:
            local = hf_hub_download(
                repo_id=REPO_ID,
                filename=remote,
                local_dir=str(dest),
            )
            size_mb = Path(local).stat().st_size / (1024 * 1024)
            return remote, size_mb, None
        except Exception as exc:  # noqa: BLE001 - report per-file errors, keep going
            return remote, 0.0, repr(exc)

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, remote): remote for remote in files}
        for future in as_completed(futures):
            remote, size_mb, error = future.result()
            if error:
                failed.append(remote)
                print(f"  [FAIL] {remote}: {error}", flush=True)
            else:
                print(f"  [OK]   {remote}  ({size_mb:.1f} MB)", flush=True)

    if failed:
        print(f"\nDone with {len(failed)} failure(s): {', '.join(failed)}")
    else:
        print("\nAll files downloaded.")


if __name__ == "__main__":
    main()
