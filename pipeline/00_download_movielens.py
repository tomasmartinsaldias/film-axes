"""Download and extract MovieLens 32M and 25M datasets into data/raw/.

Usage: python pipeline/00_download_movielens.py [--force]
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://files.grouplens.org/datasets/movielens/"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS: dict[str, tuple[str, ...]] = {
    "ml-32m": ("links.csv", "ratings.csv"),
    "ml-25m": ("links.csv", "genome-scores.csv", "genome-tags.csv"),
}


def download_and_extract(name: str, files: tuple[str, ...], force: bool) -> None:
    """Download <name>.zip if needed and extract the required CSV files."""
    out_dir = RAW_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((out_dir / f).exists() for f in files):
        print(f"skip {name} (already extracted)")
        return

    zip_path = RAW_DIR / f"{name}.zip"
    local_zip = out_dir / f"{name}.zip"
    if not force and local_zip.exists() and not zip_path.exists():
        zip_path = local_zip
    if force or not zip_path.exists():
        print(f"downloading {name}.zip...")
        partial = zip_path.with_name(f"{name}.zip.part")
        with urllib.request.urlopen(f"{BASE_URL}{name}.zip", timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
            expected = response.headers.get("Content-Length")
        if expected and partial.stat().st_size != int(expected):
            raise OSError(f"incomplete download: {name}.zip")
        partial.replace(zip_path)

    print(f"extracting {name}...")
    with zipfile.ZipFile(zip_path) as zf:
        for fname in files:
            member = f"{name}/{fname}"
            target = out_dir / fname
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    zip_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="download and extract again even if files exist")
    args = parser.parse_args()
    for name, files in DATASETS.items():
        download_and_extract(name, files, args.force)


if __name__ == "__main__":
    main()
