"""Configuration defaults loaded from environment variables."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
_ARTIFACTS_DIR = ROOT_DIR / "data" / "artifacts"
_MOCKS_DIR = ROOT_DIR / "data" / "mocks"
_AUTO_DATA_DIR = _ARTIFACTS_DIR if (_ARTIFACTS_DIR / "catalog_7axes.parquet").is_file() else _MOCKS_DIR

DEFAULT_DATA_DIR = Path(os.getenv("DATA_DIR", _AUTO_DATA_DIR))
DEFAULT_ANCHORS_PATH = Path(os.getenv("ANCHORS_PATH", ROOT_DIR / "data" / "curated" / "anchors_14.yaml"))
TMDB_REGION = os.getenv("TMDB_REGION", "AR")
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

MAX_ZIP_BYTES = 20 * 1024 * 1024
MIN_IMPORT_SIGNAL = 10
