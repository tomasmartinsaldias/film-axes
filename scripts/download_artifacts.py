"""Download runtime artifacts from a Hugging Face Dataset repo when absent locally."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

RUNTIME_FILES = [
    "archetypes_gmm.json",
    "axes_report.json",
    "catalog_7axes.parquet",
    "cold_start_bank.parquet",
    "crew_roles.parquet",
    "doc_minilm.npy",
    "genome_full.npz",
    "item_knn_index.json",
    "item_knn_top50.npz",
    "minilm_calibrator.json",
    "pop_mean.npy",
    "review_background.json",
    "sigma0.npy",
    "subs_tfidf_svd64.npz",
    "svd_item_factors.npz",
    "svd_item_index.json",
    "title_lookup.parquet",
    "models/anchors_minilm.npy",
    "models/review_encoder.onnx",
    "models/tokenizer/tokenizer.json",
]

OPTIONAL_FILES = [
    "archetypes_v2_model.npz",
]


def download_artifacts(repo_id: str, out_dir: Path, token: str = "") -> None:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main"
    out_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=120.0, follow_redirects=True, headers=headers) as client:
        for rel in [*RUNTIME_FILES, *OPTIONAL_FILES]:
            target = out_dir / rel
            if target.is_file() and target.stat().st_size > 0:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"{base_url}/{rel}"
            with client.stream("GET", url) as resp:
                if resp.status_code == 404 and rel in OPTIONAL_FILES:
                    continue
                resp.raise_for_status()
                tmp = target.with_suffix(target.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
                tmp.replace(target)
                print(f"Downloaded {rel}")


def main() -> int:
    repo_id = os.getenv("HF_ARTIFACTS_REPO", "").strip()
    if not repo_id:
        print("HF_ARTIFACTS_REPO not set; skipping download.")
        return 0
    out_dir = Path(os.getenv("DATA_DIR", "data/artifacts"))
    if (out_dir / "catalog_7axes.parquet").is_file():
        print(f"Artifacts already present in {out_dir}")
        return 0
    token = os.getenv("HF_TOKEN", "").strip()
    download_artifacts(repo_id, out_dir, token=token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
