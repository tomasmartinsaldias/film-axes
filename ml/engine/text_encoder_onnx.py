"""STUB (doc 4 §4.1.3): deterministic pseudo-embeddings, with no semantic meaning."""

import hashlib

import numpy as np


def _random(text: str, size: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed).uniform(-1, 1, size).astype(np.float32)


def encode_texts(texts: list[str]) -> np.ndarray:
    out = np.array([_random(t, 384) for t in texts], dtype=np.float32).reshape(-1, 384)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def project_reviews(texts: list[str]) -> np.ndarray:
    return np.array([_random(t, 7) for t in texts], dtype=np.float32).reshape(-1, 7)
