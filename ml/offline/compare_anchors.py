"""Other ways of using the anchors, on the anchors-only Ridge. The wording of the anchors is not changed.

Variants fixed before looking at results. Usage: python ml/offline/compare_anchors.py   (after compare_doc_text.py)
"""

import json
import re

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr

from compare_doc_text import CACHE, MODEL, ROOT, build_texts, director_groups
from compare_graph import nested_cv
from compare_text_variants import embeddings
from contracts.schemas import AXES


def chunk_vectors(texts: list[str], model) -> tuple[np.ndarray, np.ndarray]:
    """One vector per chunk, and the film each chunk belongs to (same chunking as compare_doc_text.embed)."""
    tokenizer, size = model.tokenizer, model.max_seq_length - 2
    chunks, owners = [], []
    for i, text in enumerate(texts):
        ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        for start in range(0, max(len(ids), 1), size):
            chunks.append(tokenizer.decode(ids[start:start + size]))
            owners.append(i)
    return model.encode(chunks, batch_size=16, normalize_embeddings=True, show_progress_bar=False), np.array(owners)


def with_differences(cos: np.ndarray) -> np.ndarray:
    return np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])


def main() -> None:
    from sentence_transformers import SentenceTransformer

    catalog = pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
    gold = pl.read_csv(ROOT / "data/curated/gold_standard_250.csv")
    films = gold.select("tconst", *[f"ax_{a}" for a in AXES]).join(catalog, on="tconst", how="left", maintain_order="left")
    wiki = json.loads((CACHE / "wiki_gold.json").read_text(encoding="utf-8"))
    texts = [build_texts(r, json.loads((CACHE / "tmdb" / f"{r['tconst']}.json").read_text(encoding="utf-8")),
                         wiki[r["tconst"]])["actual"] for r in films.iter_rows(named=True)]

    model = SentenceTransformer(MODEL)
    chunks, owners = chunk_vectors(texts, model)
    mean = np.zeros((len(texts), chunks.shape[1]))
    np.add.at(mean, owners, chunks)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    drift = float(np.abs(mean - embeddings("actual")).max())
    print(f"{len(chunks)} chunks; max difference with the cached film vectors: {drift:.4f}", flush=True)

    anchors = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))
    paragraphs = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    phrases = [[p.strip(" .") for p in re.split(r"[,:;]", text) if p.strip(" .")] for text in paragraphs]
    flat = [p for pole in phrases for p in pole]
    print(f"{len(flat)} phrases", flush=True)
    whole = model.encode(paragraphs, normalize_embeddings=True)
    single = model.encode(flat, normalize_embeddings=True)
    ends = np.cumsum([len(p) for p in phrases])
    prototype = np.vstack([single[end - len(p):end].mean(0) for end, p in zip(ends, phrases)])
    prototype /= np.linalg.norm(prototype, axis=1, keepdims=True)

    paragraph = with_differences(mean @ whole.T)
    by_phrase = mean @ single.T
    per_chunk = chunks @ whole.T
    best = np.vstack([per_chunk[owners == i].max(0) for i in range(len(texts))])
    average = np.vstack([per_chunk[owners == i].mean(0) for i in range(len(texts))])
    variants = {
        "parrafo (actual)": ([paragraph], [[1]]),
        "promedio_de_frases": ([with_differences(mean @ prototype.T)], [[1]]),
        "frases_sueltas": ([by_phrase], [[1]]),
        "parrafo+frases_sueltas": ([paragraph, by_phrase], [[1], [0.1, 0.3, 1, 3]]),
        "por_fragmento_max_y_media": ([np.hstack([with_differences(best), with_differences(average)])], [[1]]),
    }
    groups = director_groups(films["director_ids"].to_list())
    rows = []
    for axis in AXES:
        y = films[f"ax_{axis}"].to_numpy()
        rows.append({"axis": axis} | {name: float(spearmanr(nested_cv(bl, w, y, groups), y).statistic)
                                      for name, (bl, w) in variants.items()})
        print(f"done {axis}", flush=True)
    table = pl.DataFrame(rows)
    table = pl.concat([table, pl.DataFrame([{"axis": "media"} | {c: float(table[c].mean()) for c in table.columns[1:]}])])
    for column in table.columns[1:]:
        print(f"{column:28s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(table["axis"], table[column])))
    table.write_csv(CACHE / "review" / "compare_anchors.csv")


if __name__ == "__main__":
    main()
