"""
Resumable HTTP Range Downloader for Qwen3-30B-A3B-Instruct-2507 GGUF models.
Features:
- Ctrl+C pause and instant resume from `.part` file on disk.
- Automatic reconnect & Range-resume on CDN read timeouts or connection drops.
"""

import argparse
import hashlib
import time
from pathlib import Path
import requests


QUANT_URLS = {
    "Q2_K": (
        "Qwen3-30B-A3B-Instruct-2507-Q2_K.gguf",
        "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q2_K.gguf",
    ),
    "Q3_K_M": (
        "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
        "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
    ),
    "Q4_K_M": (
        "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
    ),
}


def verify_sha256(path: Path, expected_sha256: str):
    expected = expected_sha256.strip().lower()
    if not expected:
        return
    print(f"[Downloader] Verifying SHA-256 for {path.name}...")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    print(f"[Downloader] SHA-256 OK ({actual[:16]}...)")


def download_resumable(quant: str, out_dir: Path, max_mb: float = 0.0, max_retries: int = 10, sha256: str = ""):
    filename, url = QUANT_URLS[quant]
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / filename
    part_path = out_dir / (filename + ".part")

    if final_path.exists():
        print(f"[Downloader] Already downloaded: {final_path} ({final_path.stat().st_size / (1024**3):.2f} GB)")
        verify_sha256(final_path, sha256)
        return final_path

    # Probe total file size with retry
    total_bytes = 0
    for attempt in range(5):
        try:
            head = requests.head(url, allow_redirects=True, timeout=(15, 30))
            head.raise_for_status()
            total_bytes = int(head.headers.get("Content-Length", 0))
            break
        except requests.exceptions.RequestException as e:
            print(f"[Downloader] Metadata probe retry ({attempt+1}/5): {e}")
            time.sleep(3)

    if total_bytes == 0:
        raise RuntimeError("Could not determine remote file size.")

    print(f"[Downloader] Target: {filename} ({total_bytes / (1024**3):.2f} GB)")

    downloaded_session = 0
    session_start = time.perf_counter()
    retries = 0

    while True:
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing >= total_bytes:
            part_path.rename(final_path)
            print(f"\n[Downloader] Download complete -> {final_path}")
            verify_sha256(final_path, sha256)
            return final_path

        if existing > 0:
            print(f"\n[Downloader] Resuming from {existing / (1024**3):.2f} GB ({existing / total_bytes * 100:.1f}%)...")

        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 60)) as resp:
                if existing > 0 and resp.status_code == 200:
                    existing = 0
                    mode = "wb"
                elif resp.status_code in (200, 206):
                    mode = "ab" if existing > 0 else "wb"
                else:
                    resp.raise_for_status()
                    mode = "wb"

                retries = 0
                last_print = 0.0
                bytes_since_flush = 0

                with open(part_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=262144):
                        if not chunk:
                            continue
                        f.write(chunk)
                        existing += len(chunk)
                        downloaded_session += len(chunk)
                        bytes_since_flush += len(chunk)

                        if bytes_since_flush >= 4 * 1024 * 1024:
                            f.flush()
                            bytes_since_flush = 0

                        now = time.perf_counter()
                        if now - last_print >= 1.0:
                            elapsed = max(1e-3, now - session_start)
                            speed_mbs = (downloaded_session / (1024 * 1024)) / elapsed
                            pct = (existing / total_bytes * 100.0) if total_bytes else 0.0
                            rem_mb = max(0, total_bytes - existing) / (1024 * 1024)
                            eta_min = (rem_mb / speed_mbs / 60.0) if speed_mbs > 0 else 0.0
                            print(
                                f"\r  {pct:5.1f}% | {existing/(1024**3):5.2f}/{total_bytes/(1024**3):5.2f} GB | "
                                f"{speed_mbs:4.2f} MB/s | ETA: {eta_min:5.1f} min   ",
                                end="",
                                flush=True,
                            )
                            last_print = now

                        if max_mb > 0 and downloaded_session >= max_mb * 1024 * 1024:
                            f.flush()
                            print(f"\n[Downloader] Stopped cleanly after {downloaded_session/(1024**2):.1f} MB test chunk.")
                            return part_path

        except (requests.exceptions.RequestException, TimeoutError, ConnectionError, OSError) as e:
            retries += 1
            if retries > max_retries:
                raise RuntimeError(
                    f"Download failed after {max_retries} retries: {type(e).__name__}: {e}"
                ) from e
            wait_s = min(30, 2 ** min(retries, 5))
            print(f"\n[Downloader] Network blip ({type(e).__name__}) retry {retries}/{max_retries}. Auto-retrying in {wait_s}s...")
            time.sleep(wait_s)
            continue


def main():
    parser = argparse.ArgumentParser(description="Resumable downloader for Qwen3-30B-A3B GGUF")
    parser.add_argument("--quant", choices=list(QUANT_URLS.keys()), default="Q2_K", help="Quantization variant")
    parser.add_argument("--out-dir", type=str, default="models_gguf", help="Output directory")
    parser.add_argument("--max-mb", type=float, default=0.0, help="Stop after N MB (for testing resume)")
    parser.add_argument("--sha256", type=str, default="", help="Optional expected SHA-256 hex digest for verification")
    args = parser.parse_args()
    download_resumable(args.quant, Path(args.out_dir), max_mb=args.max_mb, sha256=args.sha256)


if __name__ == "__main__":
    main()
