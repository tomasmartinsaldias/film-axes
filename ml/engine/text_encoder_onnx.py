"""Multilingual review encoder on ONNX Runtime, CPU only (doc 4 §4.1.3, contracts.md §4.2).

Reads models/ (review_encoder.onnx, tokenizer/) and minilm_calibrator.json from DATA_DIR, once.
If the files or the runtime libraries are missing, the functions raise OSError or ImportError; importing this module
always works. ml/offline/export_minilm.py writes the files.
"""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from contracts.schemas import AXES

DIM = 384
MAX_TOKENS = 128  # the model's max_seq_length, special tokens included
BATCH = 8  # small: the fastest on CPU, and the int8 activation scales depend on the batch
REVIEW_CHUNKS = 3  # 378 tokens of each review: reading more changed the agreement by less than 0.01 (D-113)


def _data_dir() -> Path:
    return Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parents[2] / "data" / "mocks")


@lru_cache(maxsize=1)
def _load(data_dir: Path):
    """(session, tokenizer) from data_dir/models."""
    models = data_dir / "models"
    model_path, tokenizer_path = models / "review_encoder.onnx", models / "tokenizer" / "tokenizer.json"
    for path in (model_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"text encoder file not found: {path}")

    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()  # long texts are split into chunks instead
    tokenizer.no_padding()
    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session, tokenizer


@lru_cache(maxsize=1)
def _load_projection(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(coef (7, 384), intercept (7,)) of the Ridge that reads each axis from an embedding."""
    calibrator = json.loads((data_dir / "minilm_calibrator.json").read_text("utf-8"))
    if calibrator["method"] != "ridge":
        raise ValueError(f"unsupported calibration method: {calibrator['method']}")
    coef, intercept = (np.array([calibrator["axes"][axis][key] for axis in AXES], dtype=np.float32)
                       for key in ("coef", "intercept"))
    return coef, intercept


def _chunks(texts: list[str], tokenizer, max_chunks: int | None = None) -> tuple[list[list[int]], list[int]]:
    """Token ids of consecutive pieces that fit the model, and the text each piece belongs to."""
    start_id, end_id = tokenizer.token_to_id("<s>"), tokenizer.token_to_id("</s>")
    size = MAX_TOKENS - 2
    chunks, owners = [], []
    for i, encoding in enumerate(tokenizer.encode_batch(texts, add_special_tokens=False)):
        ids = encoding.ids
        for start in range(0, max(len(ids), 1), size)[:max_chunks]:
            chunks.append([start_id, *ids[start:start + size], end_id])
            owners.append(i)
    return chunks, owners


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def encode_texts(texts: list[str], max_chunks: int | None = None) -> np.ndarray:
    """(n, 384) float32, L2-normalized: the mean over the chunks of each text (all of them unless max_chunks).

    The int8 model sets its activation scales per batch, so a text can differ very slightly with its batch mates.
    """
    if not texts:
        return np.zeros((0, DIM), dtype=np.float32)
    if max_chunks:  # do not even tokenize what cannot fit
        texts = [t[:max_chunks * MAX_TOKENS * 10] for t in texts]
    session, tokenizer = _load(_data_dir())
    return encode_chunked(texts, tokenizer,
                          lambda ids, mask: session.run(None, {"input_ids": ids, "attention_mask": mask})[0],
                          max_chunks)


def encode_chunked(texts: list[str], tokenizer, pooled, max_chunks: int | None = None) -> np.ndarray:
    """encode_texts with any backend: `pooled(input_ids, attention_mask)` returns one vector per chunk."""
    pad_id = tokenizer.token_to_id("<pad>")
    chunks, owners = _chunks(texts, tokenizer, max_chunks)
    vectors = np.zeros((len(chunks), DIM), dtype=np.float32)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))  # similar lengths together: less padding
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        width = max(len(chunks[i]) for i in rows)
        ids = np.full((len(rows), width), pad_id, dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for line, i in enumerate(rows):
            ids[line, :len(chunks[i])] = chunks[i]
            mask[line, :len(chunks[i])] = 1
        vectors[rows] = pooled(ids, mask)
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    np.add.at(out, owners, _normalize(vectors))
    return _normalize(out)


def project_reviews(texts: list[str]) -> np.ndarray:
    """(n, 7) float32 in [-1, 1]: the axes each review reads as; long reviews are cut at REVIEW_CHUNKS chunks."""
    if not texts:
        return np.zeros((0, len(AXES)), dtype=np.float32)
    coef, intercept = _load_projection(_data_dir())
    return np.clip(encode_texts(texts, REVIEW_CHUNKS) @ coef.T + intercept, -1, 1).astype(np.float32)
