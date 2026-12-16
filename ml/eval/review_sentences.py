"""D-154 / D-158: does a sentence classifier (themes / form / plot / other) improve review_voice words?

Step 1: compares two declared classifiers (MiniLM vs MiniLM + TF-IDF) on an 80/20 stratified split
of Gemini-labeled sentences (ml.offline.label_review_sentences). Stops if the winner's binary F1 is below 0.70
or fails to beat keep-all F1 by at least 0.05.
Step 2: writes blind A/B word lists outside the repo for human raters and runs a 3-vote Gemini judge
on the 3 critic profiles (aggregates only in reports/review_sentences.json).

    python -m ml.eval.review_sentences --data-dir data/artifacts --blind-out <carpeta fuera del repo>
"""

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl

from ml.engine import review_words as rw
from ml.offline.label_review_sentences import OUT as LABELS_PATH
from ml.offline.label_review_sentences import load_api_key, profiles, split_sentences

ROOT = Path(__file__).resolve().parents[2]
KEEP = ("themes", "form")  # labels whose sentences feed the word list (D-154)
MIN_BINARY_F1 = 0.70
MIN_GAIN_OVER_KEEP_ALL = 0.05  # D-158: must beat sending every sentence to the list
REPORT = ROOT / "reports" / "review_sentences.json"
SEED = 42
JUDGE_MODEL = "gemini-3.5-flash"
JUDGE_TEMPERATURE = 1.0
JUDGE_REVIEWS = 30
JUDGE_VOTES = 3
CRITIC_JUDGES = ("brussat", "rob_gonsalves", "tony_medley")
HUMAN_EXPORTS = ("export_6", "export_0", "export_3")


class _MiniLmTfidf:
    """Wrapper combining MiniLM embeddings with a fitted TF-IDF vectorizer."""

    def __init__(self, tfidf, clf) -> None:
        self.tfidf = tfidf
        self.clf = clf

    def predict(self, X_minilm: np.ndarray, texts: list[str]) -> np.ndarray:
        from scipy.sparse import csr_matrix, hstack

        X = hstack([csr_matrix(X_minilm), self.tfidf.transform(texts)])
        return self.clf.predict(X)


def embed(texts: list[str]) -> np.ndarray:
    from ml.engine.text_encoder_onnx import encode_texts

    return np.asarray(encode_texts(texts), dtype=np.float32)


def step1_passes(metrics: dict) -> bool:
    """D-154 / D-158: binary F1 >= 0.70 and at least +0.05 above keep-all baseline."""
    return (
        metrics["f1_binary"] >= MIN_BINARY_F1
        and metrics["f1_binary"] + 1e-9 >= metrics["f1_keep_all"] + MIN_GAIN_OVER_KEEP_ALL
    )


def _eval_metrics(yte: np.ndarray, pred: np.ndarray, n_train: int) -> dict:
    from sklearn.metrics import f1_score

    keep_true, keep_pred = np.isin(yte, KEEP), np.isin(pred, KEEP)
    p = float(keep_true.mean())
    return {
        "n_train": n_train,
        "n_test": len(yte),
        "f1_binary": round(float(f1_score(keep_true, keep_pred)), 3),
        "f1_macro4": round(float(f1_score(yte, pred, average="macro")), 3),
        "accuracy4": round(float((pred == yte).mean()), 3),
        "share_keep_test": round(p, 3),
        "f1_keep_all": round(2 * p / (1 + p), 3),
    }


def classifier_step(df: pl.DataFrame) -> tuple[str, dict[str, dict], object]:
    """Evaluate minilm and minilm_tfidf on the same 80/20 split, return (winner_name, variants, refitted_model)."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    sentences = df["sentence"].to_list()
    X = embed(sentences)
    y = np.array(df["label"].to_list())
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)

    m_minilm = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X[tr_idx], y[tr_idx])
    metrics_minilm = _eval_metrics(y[te_idx], m_minilm.predict(X[te_idx]), len(tr_idx))

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)
    Xtr_sp = hstack([csr_matrix(X[tr_idx]), tfidf.fit_transform([sentences[i] for i in tr_idx])])
    Xte_sp = hstack([csr_matrix(X[te_idx]), tfidf.transform([sentences[i] for i in te_idx])])
    m_tfidf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr_sp, y[tr_idx])
    metrics_tfidf = _eval_metrics(y[te_idx], m_tfidf.predict(Xte_sp), len(tr_idx))

    variants = {"minilm": metrics_minilm, "minilm_tfidf": metrics_tfidf}
    if metrics_tfidf["f1_binary"] > metrics_minilm["f1_binary"]:
        full_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)
        X_full = hstack([csr_matrix(X), full_tfidf.fit_transform(sentences)])
        full_clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X_full, y)
        return "minilm_tfidf", variants, _MiniLmTfidf(full_tfidf, full_clf)

    full_clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)
    return "minilm", variants, full_clf


def filtered_history(hist: list, model) -> list:
    """Loved >= MIN_REVIEW_CHARS reduced to themes/form sentences; non-loved >= MIN_REVIEW_CHARS kept untouched."""
    loved = rw._loved_mask(hist)
    out, texts, where = [], [], []
    for h, is_loved in zip(hist, loved):
        long_enough = bool(h.review) and len(rw._clean_text(h.review).strip()) >= rw.MIN_REVIEW_CHARS
        if not long_enough:
            out.append(dataclasses.replace(h, review=None))
        elif not is_loved:
            out.append(h)  # keep non-loved reviews untouched for author-style correction
        else:
            sents = split_sentences(h.review)
            where.append((len(out), len(texts), len(sents)))
            texts += sents
            out.append(dataclasses.replace(h, review=None))
    if texts:
        X = embed(texts)
        pred = model.predict(X, texts) if isinstance(model, _MiniLmTfidf) else model.predict(X)
        keep = np.isin(pred, KEEP)
        for i, start, n in where:
            kept = [t for t, k in zip(texts[start:start + n], keep[start:start + n]) if k]
            out[i] = dataclasses.replace(hist[i], review=" ".join(kept) or None)
    return out


def background_without_author(bg: rw.ReviewBackground, hist: list) -> rw.ReviewBackground:
    """Drop the raw author's fingerprint from bg so filtered/length-gated histories still exclude self."""
    author_fp = rw.reviews_fingerprint(h.review for h in hist)
    return rw.ReviewBackground(sources={k: v for k, v in bg.sources.items() if k != author_fp})


def _judge_request(prompt: str, api_k: str) -> dict:
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": JUDGE_TEMPERATURE,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "choice": {"type": "STRING", "enum": ["A", "B"]},
                    "reason": {"type": "STRING"},
                },
                "required": ["choice", "reason"],
            },
        },
    }
    call = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{JUDGE_MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": api_k, "Content-Type": "application/json"},
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(call, timeout=300) as response:
                return json.loads(json.load(response)["candidates"][0]["content"]["parts"][0]["text"])
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if error.code not in (429, 500, 503):
                raise SystemExit(f"Gemini judge HTTP {error.code}: {detail[:300]}") from None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(20 * (attempt + 1))
    raise SystemExit("Gemini judge did not answer; rerun to continue from the cache")


def judge_critics(
    critic_data: dict[str, tuple[list, list[str], list[str], dict[str, str]]],
    judge_cache: Path,
    env_file: Path | None,
) -> dict:
    """Run 3-vote Gemini judge on each critic using 30 random loved reviews; return aggregate outcomes."""
    judge_cache.mkdir(parents=True, exist_ok=True)
    api_k: str | None = None
    per_critic: dict[str, dict] = {}
    for author in CRITIC_JUDGES:
        if author not in critic_data:
            continue
        hist, list_a, list_b, mapping = critic_data[author]
        loved = rw._loved_mask(hist)
        pool = sorted(
            (h.tconst, rw._clean_text(h.review).strip())
            for h, is_loved in zip(hist, loved)
            if is_loved and h.review and len(rw._clean_text(h.review).strip()) >= rw.MIN_REVIEW_CHARS
        )
        sample = random.Random(SEED).sample(pool, min(JUDGE_REVIEWS, len(pool)))
        reviews_blob = "\n".join(f"[{i + 1}] {rev}" for i, (_, rev) in enumerate(sample))
        str_a = " · ".join(list_a) or "(no se muestra)"
        str_b = " · ".join(list_b) or "(no se muestra)"
        prompt = (
            "You are comparing two 12-word summaries (List A and List B) of a film critic's taste, "
            f"based on {len(sample)} of their loved reviews below.\n"
            "Choose which list better captures what this critic actually cares about, notices, "
            "and writes about in cinema (themes, ideas, craft, sensibility).\n\n"
            f"List A: {str_a}\nList B: {str_b}\n\nReviews:\n{reviews_blob}\n\n"
            'Answer only with JSON: {"choice": "A" or "B", "reason": "<brief 1-2 sentence explanation>"}.'
        )
        votes = {"clasificador": 0, "largo": 0}
        for run in range(1, JUDGE_VOTES + 1):
            key = hashlib.sha1(f"{JUDGE_MODEL}|{author}|{run}|{str_a}|{str_b}|{reviews_blob}".encode()).hexdigest()
            path = judge_cache / f"{key}.json"
            if not path.exists():
                if api_k is None:
                    api_k = load_api_key(env_file)
                path.write_text(json.dumps(_judge_request(prompt, api_k), ensure_ascii=False), "utf-8")
            ans = json.loads(path.read_text("utf-8"))
            label = mapping[ans["choice"]]
            votes[label] += 1
        winner = "clasificador" if votes["clasificador"] > votes["largo"] else "largo"
        per_critic[author] = {"votes": votes, "winner": winner, "n_reviews": len(sample)}
    wins = sum(1 for v in per_critic.values() if v["winner"] == "clasificador")
    return {"model": JUDGE_MODEL, "votes_per_critic": JUDGE_VOTES, "critics": per_critic,
            "clasificador_wins": wins, "total_critics": len(per_critic)}


def main() -> None:
    from ml.engine.catalog import load_catalog

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "artifacts")
    ap.add_argument("--exports-dir", type=Path, default=ROOT / "data" / "raw" / "letterboxd")
    ap.add_argument("--critics-dir", type=Path, default=ROOT / "data" / "curated" / "critics_profiles")
    ap.add_argument("--labels-path", type=Path, default=LABELS_PATH)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "cache" / "review")
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--blind-out", type=Path, required=True, help="local folder for the blind lists (never the repo)")
    args = ap.parse_args()

    os.environ["DATA_DIR"] = str(args.data_dir)
    repo = REPORT.parents[1]
    if args.blind_out.resolve().is_relative_to(repo):
        raise SystemExit("--blind-out must be outside the repo: the lists contain words from real exports")
    logging.disable(logging.WARNING)

    df = pl.read_parquet(args.labels_path).filter(pl.col("label").is_not_null())
    chosen, variants, model = classifier_step(df)
    metrics = variants[chosen]
    passes = step1_passes(metrics)
    report: dict = {
        "variants": variants,
        "chosen_variant": chosen,
        "classifier": metrics,
        "passes_step1": passes,
    }
    print(json.dumps({"chosen_variant": chosen, "variants": variants, "passes_step1": passes}))
    if not passes:
        print("paso 1 no pasa: se corta (D-154, D-158)")
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=1), "utf-8")
        return

    cat = load_catalog(args.data_dir)
    bg = rw.load_background(args.data_dir)
    rng = random.Random(SEED)
    blind, key = [], {}
    critic_data: dict[str, tuple[list, list[str], list[str], dict[str, str]]] = {}
    individual_texts: dict[str, str] = {}
    for author, hist in profiles(cat, args.exports_dir, args.critics_dir):
        author_bg = background_without_author(bg, hist)
        base = rw.review_voice(hist, author_bg)
        if base is None:
            continue
        filtered = filtered_history(hist, model)
        old_min = rw.MIN_REVIEW_CHARS
        rw.MIN_REVIEW_CHARS = 0  # the length gate already ran on the full review in filtered_history
        try:
            variant = rw.review_voice(filtered, author_bg)
        finally:
            rw.MIN_REVIEW_CHARS = old_min
        lists = [("largo", base.words), ("clasificador", variant.words if variant else [])]
        rng.shuffle(lists)
        mapping = {"A": lists[0][0], "B": lists[1][0]}
        key[author] = mapping
        block = (
            f"{author}\n  A: {' · '.join(lists[0][1]) or '(no se muestra)'}\n"
            f"  B: {' · '.join(lists[1][1]) or '(no se muestra)'}\n"
        )
        blind.append(block)
        if author in CRITIC_JUDGES:
            critic_data[author] = (hist, lists[0][1], lists[1][1], mapping)
        if author in HUMAN_EXPORTS:
            individual_texts[author] = block

    args.blind_out.mkdir(parents=True, exist_ok=True)
    (args.blind_out / "ciego.txt").write_text("\n".join(blind), "utf-8")
    (args.blind_out / "clave.json").write_text(json.dumps(key, indent=1), "utf-8")
    for author, block in individual_texts.items():
        (args.blind_out / f"{author}.txt").write_text(block, "utf-8")

    judge_summary = judge_critics(critic_data, args.cache_dir / "judge", args.env_file)
    report["profiles"] = len(key)
    report["critic_judge"] = judge_summary
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1), "utf-8")
    print(f"listas a ciegas: {args.blind_out / 'ciego.txt'} ({len(key)} perfiles); la clave queda aparte")
    print(json.dumps(judge_summary))


if __name__ == "__main__":
    main()
