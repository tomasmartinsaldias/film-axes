"""Encode the doc_text of every film with the online encoder, for the theme filter (contracts.md §4.2).

With a CUDA GPU the original (float) weights of the same model are used, with the same chunking; the script prints
how close they are to the int8 model on a sample. Without one it runs the int8 model on CPU (about an hour).
Writes doc_minilm.npy: (N, 384) float16, L2-normalized, in catalog_7axes row order. Valuation tags are dropped as
when training the axes (D-75): a theme says what a film is about, not how much it is liked.

Usage: python ml/offline/encode_docs.py [--artifacts data/artifacts] [--force]
"""

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl

from export_minilm import MODEL
from ml.engine.text_encoder_onnx import _load, encode_chunked, encode_texts
from train_axes_ridge import without_valuation

ROOT = Path(__file__).resolve().parents[2]
STEP = 1000


def gpu_encoder(tokenizer):
    """encode_texts on the GPU with the original weights, or None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL).float().eval().cuda()

    def pooled(ids, mask):
        ids, mask = torch.from_numpy(ids).cuda(), torch.from_numpy(mask).cuda()
        with torch.inference_mode():
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        weight = mask.unsqueeze(-1).float()
        return ((hidden * weight).sum(1) / weight.sum(1)).cpu().numpy()

    return lambda texts: encode_chunked(texts, tokenizer, pooled)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data/artifacts")
    parser.add_argument("--force", action="store_true", help="overwrite an existing doc_minilm.npy")
    args = parser.parse_args()
    out = args.artifacts / "doc_minilm.npy"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force to overwrite it")
    os.environ["DATA_DIR"] = str(args.artifacts)

    order = pl.read_parquet(args.artifacts / "catalog_7axes.parquet").select("tconst")
    docs = pl.read_parquet(args.artifacts / "catalog_base.parquet").select("tconst", "doc_text")
    texts = order.join(docs, on="tconst", how="left", maintain_order="left")["doc_text"].to_list()
    if missing := sum(t is None for t in texts):
        raise SystemExit(f"{missing} films of catalog_7axes have no doc_text in catalog_base")

    encode = gpu_encoder(_load(args.artifacts)[1])
    if encode:
        sample = [without_valuation(t) for t in texts[::len(texts) // 100 or 1]]
        cosine = (encode(sample) * encode_texts(sample)).sum(1)
        print(f"GPU vs int8 on {len(sample)} texts: cosine mean {cosine.mean():.4f}, min {cosine.min():.4f}")
    encode = encode or encode_texts

    vectors = np.zeros((len(texts), 384), dtype=np.float16)
    for start in range(0, len(texts), STEP):
        part = [without_valuation(t) for t in texts[start:start + STEP]]
        vectors[start:start + len(part)] = encode(part)
        print(f"{start + len(part)}/{len(texts)}", flush=True)
    np.save(out, vectors)
    print(f"wrote {out} ({vectors.nbytes / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
