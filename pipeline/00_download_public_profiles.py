"""Download (shallow clone) the public profile datasets into data/raw/public_profiles/.

Repositories already present are not downloaded again unless --force is passed.

Usage:
    python pipeline/00_download_public_profiles.py [--force]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "public_profiles"

REPOS = {
    "fameboxd": "https://github.com/joshuarichards001/fameboxd.git",
    "sight-and-sound": "https://github.com/serve-and-volley/sight-and-sound-poll-data.git",
}


def sync_repo(name: str, url: str, force: bool) -> None:
    target = OUT_DIR / name
    if target.exists():
        if (target / ".git").exists() and not force:
            print(f"skip {name} (already cloned at {target})")
            return
        shutil.rmtree(target)
    print(f"cloning {name} from {url}...")
    subprocess.run(["git", "clone", "--depth", "1", url, str(target)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-clone even if the directory already exists")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in REPOS.items():
        sync_repo(name, url, args.force)


if __name__ == "__main__":
    main()
