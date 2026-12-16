"""D-154: does a sentence classifier (themes / form / plot / other) improve the review_voice words?

Step 1: logistic regression on the app's MiniLM embeddings, trained on 80 % of the Gemini-labeled sentences
(ml.offline.label_review_sentences), measured on 20 %. Stops if the binary F1 ("goes to the word list") is below 0.70.
Step 2: for the profiles that show words today, writes both word lists in random order for a blind comparison
(local only: the exports are personal).

    python -m ml.eval.review_sentences --data-dir data/artifacts --blind-out <carpeta fuera del repo>
"""

import argparse
import dataclasses
import json
import logging
import random
from pathlib import Path

import numpy as np
import polars as pl

from ml.engine import review_words as rw
from ml.offline.label_review_sentences import OUT as LABELS_PATH
from ml.offline.label_review_sentences import profiles, split_sentences

KEEP = ("themes", "form")  # labels whose sentences feed the word list (D-154)
MIN_BINARY_F1 = 0.70
MIN_GAIN_OVER_KEEP_ALL = 0.05  # D-158: must beat sending every sentence to the list
REPORT = Path(__file__).resolve().parents[2] / "reports" / "review_sentences.json"
SEED = 42


def embed(texts: list[str]) -> np.ndarray:
    from ml.engine.text_encoder_onnx import encode_texts

    return np.asarray(encode_texts(texts), dtype=np.float32)


def classifier_step(df: pl.DataFrame) -> tuple[dict, object]:
    """(metrics, model trained on every labeled sentence)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split

    X, y = embed(df["sentence"].to_list()), np.array(df["label"].to_list())
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
    pred = model.predict(Xte)
    keep_true, keep_pred = np.isin(yte, KEEP), np.isin(pred, KEEP)
    metrics = {"n_train": len(ytr), "n_test": len(yte),
               "f1_binary": round(float(f1_score(keep_true, keep_pred)), 3),
               "f1_macro4": round(float(f1_score(yte, pred, average="macro")), 3),
               "accuracy4": round(float((pred == yte).mean()), 3),
               "share_keep_test": round(float(keep_true.mean()), 3)}
    return metrics, LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)


def filtered_history(hist: list, model) -> list:
    """Each long review reduced to its themes/form sentences; short reviews dropped as in D-153."""
    out, texts, where = [], [], []
    for h in hist:
        if h.review and len(rw._clean_text(h.review).strip()) >= rw.MIN_REVIEW_CHARS:
            sents = split_sentences(h.review)
            where.append((len(out), len(texts), len(sents)))
            texts += sents
        out.append(dataclasses.replace(h, review=None))
    if texts:
        keep = np.isin(model.predict(embed(texts)), KEEP)
        for i, start, n in where:
            kept = [t for t, k in zip(texts[start:start + n], keep[start:start + n]) if k]
            out[i] = dataclasses.replace(hist[i], review=" ".join(kept) or None)
    return out


def main() -> None:
    from ml.engine.catalog import load_catalog

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    ap.add_argument("--exports-dir", type=Path, default=Path("data/raw/letterboxd"))
    ap.add_argument("--critics-dir", type=Path, default=Path("data/curated/critics_profiles"))
    ap.add_argument("--blind-out", type=Path, required=True, help="local folder for the blind lists (never the repo)")
    args = ap.parse_args()
    repo = REPORT.parents[1]
    if args.blind_out.resolve().is_relative_to(repo):
        raise SystemExit("--blind-out must be outside the repo: the lists contain words from real exports")
    logging.disable(logging.WARNING)
    df = pl.read_parquet(LABELS_PATH).filter(pl.col("label").is_not_null())
    metrics, model = classifier_step(df)
    print(json.dumps(metrics))
    p = metrics["share_keep_test"]
    metrics["f1_keep_all"] = round(2 * p / (1 + p), 3)
    report = {"classifier": metrics, "passes_step1": metrics["f1_binary"] >= MIN_BINARY_F1
              and metrics["f1_binary"] >= metrics["f1_keep_all"] + MIN_GAIN_OVER_KEEP_ALL}
    if not report["passes_step1"]:
        print("paso 1 no pasa: se corta (D-154, D-158)")
        REPORT.write_text(json.dumps(report, indent=1), "utf-8")
        return

    cat = load_catalog(args.data_dir)
    bg = rw.load_background(args.data_dir)
    rng = random.Random(SEED)
    blind, key = [], {}
    for author, hist in profiles(cat, args.exports_dir, args.critics_dir):
        base = rw.review_voice(hist, bg)
        if base is None:
            continue
        old_min = rw.MIN_REVIEW_CHARS
        rw.MIN_REVIEW_CHARS = 0  # the length gate already ran on the full review in filtered_history
        try:
            variant = rw.review_voice(filtered_history(hist, model), bg)
        finally:
            rw.MIN_REVIEW_CHARS = old_min
        lists = [("largo", base.words), ("clasificador", variant.words if variant else [])]
        rng.shuffle(lists)
        key[author] = {"A": lists[0][0], "B": lists[1][0]}
        blind.append(f"{author}\n  A: {' · '.join(lists[0][1]) or '(no se muestra)'}\n"
                     f"  B: {' · '.join(lists[1][1]) or '(no se muestra)'}\n")
    args.blind_out.mkdir(parents=True, exist_ok=True)
    (args.blind_out / "ciego.txt").write_text("\n".join(blind), "utf-8")
    (args.blind_out / "clave.json").write_text(json.dumps(key, indent=1), "utf-8")
    report["profiles"] = len(key)
    REPORT.write_text(json.dumps(report, indent=1), "utf-8")
    print(f"listas a ciegas: {args.blind_out / 'ciego.txt'} ({len(key)} perfiles); la clave queda aparte")


if __name__ == "__main__":
    main()
