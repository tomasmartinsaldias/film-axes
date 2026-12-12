"""Download the public IMDb TSVs into data/raw/imdb/. Files already there are not downloaded again.

Usage: python pipeline/00_download_imdb.py [--force]
"""

import argparse
import shutil
import urllib.request
from pathlib import Path

BASE_URL = "https://datasets.imdbws.com/"
FILES = (
    "title.basics.tsv.gz",  # title, year, runtime, genres
    "title.ratings.tsv.gz",  # rating, votes
    "title.crew.tsv.gz",  # director and writer ids
    "name.basics.tsv.gz",  # director names
    "title.akas.tsv.gz",  # alternative titles (title_lookup)
    "title.principals.tsv.gz",  # cast and composers
)
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "imdb"


def download(name: str, force: bool) -> None:
    target = OUT_DIR / name
    if target.exists() and not force:
        print(f"skip {name} (already downloaded)")
        return
    print(f"downloading {name}...")
    partial = target.with_name(name + ".part")
    with urllib.request.urlopen(BASE_URL + name, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
        expected = response.headers.get("Content-Length")
    if expected and partial.stat().st_size != int(expected):
        raise OSError(f"incomplete download: {name}")
    partial.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, args.force)


if __name__ == "__main__":
    main()
