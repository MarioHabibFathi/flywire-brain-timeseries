"""Download required FlyWire v783 whole-brain connectome files into data/connectome/.

Sources (CC-BY 4.0):
1. Connections table (~813 MB): Zenodo Record 10676866 (Dorkenwald et al., Nature 2024)
2. Neuron & NT annotations (~30 MB): flyconnectome/flywire_annotations (Schlegel et al., Nature 2024)
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONNECTIONS_URL = "https://zenodo.org/records/10676866/files/proofread_connections_783.feather?download=1"
ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
    "main/supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)

CONNECTIONS_DEST = ROOT / "data" / "connectome" / "proofread_connections_783.feather"
ANNOTATIONS_DEST = (
    ROOT / "data" / "connectome" / "annotations_schlegel2024" / "Supplemental_file1_neuron_annotations.tsv"
)


def download_file(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> None:
    """Download a file atomically via a .tmp sibling with live CLI progress."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")

    print(f"\nDownloading: {url}")
    print(f"Destination: {dest_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "Bio-CR-RL/14.5"})

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            total_bytes = int(response.headers.get("Content-Length", 0))
            total_mb = total_bytes / (1024 * 1024) if total_bytes > 0 else 0.0
            start_time = time.time()
            downloaded = 0

            with temp_path.open("wb") as fh:
                while chunk := response.read(chunk_size):
                    fh.write(chunk)
                    downloaded += len(chunk)
                    elapsed = max(time.time() - start_time, 1e-5)
                    mb_down = downloaded / (1024 * 1024)
                    speed = mb_down / elapsed
                    if total_bytes > 0:
                        pct = 100.0 * downloaded / total_bytes
                        print(
                            f"\rProgress: [{mb_down:6.1f} / {total_mb:6.1f} MB] ({pct:5.1f}%) "
                            f"at {speed:4.1f} MB/s",
                            end="",
                            flush=True,
                        )
                    else:
                        print(f"\rDownloaded: {mb_down:6.1f} MB at {speed:4.1f} MB/s", end="", flush=True)
        print()
        temp_path.replace(dest_path)
        print(f"Saved: {dest_path}")
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FlyWire v783 connections and annotations.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    args = parser.parse_args()

    for label, url, dest in (
        ("FlyWire v783 proofread connections", CONNECTIONS_URL, CONNECTIONS_DEST),
        ("Schlegel et al. (2024) neuron annotations", ANNOTATIONS_URL, ANNOTATIONS_DEST),
    ):
        if dest.is_file() and not args.force:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[OK] {label} already present ({size_mb:.1f} MB): {dest}")
        else:
            download_file(url, dest)


if __name__ == "__main__":
    main()
