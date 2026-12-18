"""A/B evaluation and parameter calibration for spoiler-safe `plot_evidence`.

Phase 1 (no LLM calls): calibrates `PLOT_EVIDENCE_MIN_SCORE` and `SAFE_PLOT_FRACTION`
against real `film_plots.parquet` + MiniLM ONNX using positive vs. placebo queries
from `ml/eval/thematic_queries.yaml`.

Phase 2 (LLM A/B via `run_copilot_agent`): compares Arm A (plot_evidence off) vs.
Arm B (plot_evidence on) on latency, tool rounds, reply length, films cited,
context-lift (when passages/overview lack the concept), and grounding alignment.

Usage:
    uv run python -m ml.eval.eval_plot_evidence_ab --phase 1
    uv run python -m ml.eval.eval_plot_evidence_ab --phase 2
    uv run python -m ml.eval.eval_plot_evidence_ab --phase all
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR") or (REPO_ROOT / "data" / "artifacts"))
os.environ.setdefault("DATA_DIR", str(DATA_DIR))

from backend import copilot as cp
from backend import copilot_tools as ct
from backend.models import CopilotAgentMessage
from ml.engine import plot_evidence as pe
from ml.engine.catalog import load_catalog
from ml.engine.text_encoder_onnx import encode_texts

QUERIES_PATH = REPO_ROOT / "ml" / "eval" / "thematic_queries.yaml"


def _load_search_queries() -> list[dict[str, Any]]:
    raw = yaml.safe_load(QUERIES_PATH.read_text(encoding="utf-8"))
    return [q for q in raw["queries"] if q.get("kind") == "search"]


def _query_strings(q: dict[str, Any]) -> list[str]:
    call = q.get("call") or {}
    out: list[str] = []
    if call.get("plot_text"):
        out.append(str(call["plot_text"]))
    elif q.get("query_en"):
        out.append(str(q["query_en"]))
    for t in (call.get("tags") or [])[:3]:
        out.append(f"a story about {t}")
    return out[: ct.MAX_PASSAGE_QUERIES]


def run_phase1_calibration(cat) -> dict[str, Any]:
    """Sweep min_score & safe_fraction on real Wikipedia plots (positive vs placebo queries)."""
    queries = _load_search_queries()
    plots = ct._plots(cat)
    print(f"\n=== PHASE 1: Calibration on {len(queries)} thematic_queries (plots={len(plots)}) ===")

    # Gather top-5 candidate films per query via search_catalog_tool (with plot_evidence off to isolate retrieval).
    orig_pe_films = ct.PLOT_EVIDENCE_FILMS
    ct.PLOT_EVIDENCE_FILMS = 0
    samples: list[tuple[str, str, list[str], list[str]]] = []  # (qid, plot_text, pos_qs, placebo_qs)
    try:
        for idx, q in enumerate(queries):
            call = q.get("call") or {}
            res = ct.search_catalog_tool(
                cat,
                plot_description=call.get("plot_text") or q.get("query_en"),
                tags=call.get("tags"),
                tone=call.get("tone_text"),
                limit=5,
            )
            pos_qs = _query_strings(q)
            placebo_q = queries[(idx + len(queries) // 2) % len(queries)]
            placebo_qs = _query_strings(placebo_q)
            for f in res.get("films") or []:
                tc = f["tconst"]
                plot_text = (plots.get(tc) or {}).get("plot") or f.get("overview_short") or ""
                if len(pe.split_plot_sentences(plot_text)) >= 3:
                    samples.append((q["id"], plot_text, pos_qs, placebo_qs))
    finally:
        ct.PLOT_EVIDENCE_FILMS = orig_pe_films

    print(f"Collected {len(samples)} film-query pairs with >=3 plot sentences.")

    # Sweep safe_fraction and min_score
    fractions = [0.65, 0.75, 0.85]
    thresholds = [0.30, 0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.52]

    best_cfg: dict[str, Any] = {"net_lift": -1.0}
    for frac in fractions:
        pe._cache.clear()
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        t0 = time.perf_counter()
        for _, plot_text, pos_qs, placebo_qs in samples:
            ev_pos = pe.top_plot_evidence(plot_text, pos_qs, min_score=0.0, safe_fraction=frac)
            ev_neg = pe.top_plot_evidence(plot_text, placebo_qs, min_score=0.0, safe_fraction=frac)
            pos_scores.append(ev_pos["score"] if ev_pos else 0.0)
            neg_scores.append(ev_neg["score"] if ev_neg else 0.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / max(1, len(samples))

        pos_arr = np.array(pos_scores)
        neg_arr = np.array(neg_scores)
        print(
            f"\n-- safe_fraction={frac:.2f} | avg_time={elapsed_ms:.1f}ms/film | "
            f"pos_med={np.median(pos_arr):.3f} neg_med={np.median(neg_arr):.3f} --"
        )
        print("  min_score | pos_cov | placebo_fp | net_lift (pos - fp)")
        for thr in thresholds:
            pos_cov = float((pos_arr >= thr).mean())
            neg_fp = float((neg_arr >= thr).mean())
            lift = pos_cov - neg_fp
            print(f"    {thr:.2f}    |  {pos_cov*100:5.1f}% |   {neg_fp*100:5.1f}%   |  {lift*100:+5.1f} pp")
            if lift > best_cfg["net_lift"] or (abs(lift - best_cfg["net_lift"]) < 1e-6 and neg_fp < best_cfg.get("neg_fp", 1.0)):
                best_cfg = {
                    "safe_fraction": frac,
                    "min_score": thr,
                    "pos_cov": pos_cov,
                    "neg_fp": neg_fp,
                    "net_lift": lift,
                    "ms_per_film": elapsed_ms,
                }

    print(
        f"\n[Phase 1 Recommendation] safe_fraction={best_cfg['safe_fraction']}, "
        f"min_score={best_cfg['min_score']} "
        f"(pos_cov={best_cfg['pos_cov']*100:.1f}%, placebo_fp={best_cfg['neg_fp']*100:.1f}%, "
        f"net_lift={best_cfg['net_lift']*100:+.1f} pp)"
    )
    return best_cfg


async def _run_arm(cat, queries: list[dict[str, Any]], *, plot_evidence_films: int, min_score: float, safe_fraction: float) -> list[dict[str, Any]]:
    orig_films = ct.PLOT_EVIDENCE_FILMS
    orig_min = pe.PLOT_EVIDENCE_MIN_SCORE
    orig_frac = pe.SAFE_PLOT_FRACTION
    orig_exec = cp.execute_copilot_tool

    ct.PLOT_EVIDENCE_FILMS = plot_evidence_films
    pe.PLOT_EVIDENCE_MIN_SCORE = min_score
    pe.SAFE_PLOT_FRACTION = safe_fraction
    pe._cache.clear()

    # Spy on tool calls to capture returned plot_evidence & passages per turn.
    turn_traces: list[list[dict[str, Any]]] = []
    current_trace: list[dict[str, Any]] = []

    def traced_exec(c, name, args, **kw):
        res = orig_exec(c, name, args, **kw)
        current_trace.append({"tool": name, "args": args, "res": res})
        return res

    cp.execute_copilot_tool = traced_exec
    rows: list[dict[str, Any]] = []
    try:
        for q in queries:
            current_trace = []
            t0 = time.perf_counter()
            resp = await cp.run_copilot_agent(
                [CopilotAgentMessage(role="user", content=q["text_es"])],
                catalog=cat,
            )
            dt = time.perf_counter() - t0
            turn_traces.append(current_trace)

            # Inspect search_catalog outputs for cited films
            film_evidence: dict[str, dict[str, Any]] = {}
            dossier_calls = 0
            search_calls = 0
            for tr in current_trace:
                if tr["tool"] == "search_catalog":
                    search_calls += 1
                    for f in tr["res"].get("films") or []:
                        pe_val = f.get("plot_evidence")
                        pe_text = (
                            pe_val.get("text")
                            if isinstance(pe_val, dict)
                            else (pe_val if isinstance(pe_val, str) else None)
                        )
                        film_evidence[f["tconst"]] = {
                            "title": f.get("title"),
                            "plot_evidence": pe_text,
                            "has_passage": bool(f.get("passage") or f.get("passages")),
                            "overview_short": f.get("overview_short") or "",
                        }
                elif tr["tool"] == "film_dossier":
                    dossier_calls += 1

            cited_tconsts = list(resp.films.keys())
            ev_texts = [film_evidence[tc]["plot_evidence"] for tc in cited_tconsts if tc in film_evidence and film_evidence[tc]["plot_evidence"]]
            no_passage_but_pe = sum(
                1 for tc in cited_tconsts
                if tc in film_evidence and not film_evidence[tc]["has_passage"] and film_evidence[tc]["plot_evidence"]
            )

            # Grounding alignment: cosine similarity between reply and each cited film's plot_evidence
            pe_align = 0.0
            if ev_texts and resp.reply:
                vecs = encode_texts([resp.reply] + ev_texts)
                sims = vecs[0:1] @ vecs[1:].T
                pe_align = float(sims.mean())

            words = len(resp.reply.split())
            rows.append({
                "id": q["id"],
                "text_es": q["text_es"],
                "latency_s": round(dt, 2),
                "search_calls": search_calls,
                "dossier_calls": dossier_calls,
                "cited_count": len(cited_tconsts),
                "cited_titles": [c.title for c in resp.films.values()],
                "words": words,
                "words_per_film": round(words / max(1, len(cited_tconsts)), 1),
                "pe_available_for_cited": len(ev_texts),
                "pe_filled_missing_passage": no_passage_but_pe,
                "pe_reply_cosine": round(pe_align, 3),
                "fallback": resp.fallback,
                "reply": resp.reply,
                "ev_texts": ev_texts,
            })
    finally:
        ct.PLOT_EVIDENCE_FILMS = orig_films
        pe.PLOT_EVIDENCE_MIN_SCORE = orig_min
        pe.SAFE_PLOT_FRACTION = orig_frac
        cp.execute_copilot_tool = orig_exec

    return rows


async def run_phase2_ab(cat, *, min_score: float, safe_fraction: float) -> None:
    """Run Arm A (off) vs Arm B (on) on 5 representative queries."""
    all_q = _load_search_queries()
    # Pick 5 diverse queries: q01 (doubles/prestige test) + 4 blind queries across different indices.
    pick_ids = {
        "q01_dobles_ilusion_obsesion",
        "q02_duelo_silencioso",
    }
    picked = [q for q in all_q if q["id"] in pick_ids]
    for q in all_q:
        if q["id"] not in pick_ids and q.get("blind", True):
            picked.append(q)
        if len(picked) >= 5:
            break

    print(f"\n=== PHASE 2: End-to-End LLM A/B ({len(picked)} queries, min_score={min_score}, safe_fraction={safe_fraction}) ===")
    arm_a = await _run_arm(cat, picked, plot_evidence_films=0, min_score=min_score, safe_fraction=safe_fraction)
    arm_b = await _run_arm(cat, picked, plot_evidence_films=5, min_score=min_score, safe_fraction=safe_fraction)

    def _agg(rows: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    print("\n--- Summary A vs B ---")
    for metric in ("latency_s", "search_calls", "dossier_calls", "cited_count", "words", "words_per_film"):
        va, vb = _agg(arm_a, metric), _agg(arm_b, metric)
        print(f"  {metric:16s}: A={va:6.2f}  |  B={vb:6.2f}  (delta={vb - va:+.2f})")
    print(f"  pe_available_for_cited (B avg): {_agg(arm_b, 'pe_available_for_cited'):.2f} / {_agg(arm_b, 'cited_count'):.2f} films")
    print(f"  pe_filled_missing_passage (B total): {sum(r['pe_filled_missing_passage'] for r in arm_b)}")
    print(f"  pe_reply_cosine (B avg): {_agg(arm_b, 'pe_reply_cosine'):.3f}")

    for ra, rb in zip(arm_a, arm_b):
        print(f"\n[{ra['id']}] {ra['text_es']}")
        print(f"  A ({ra['latency_s']}s, {ra['words']}w, {ra['cited_titles']}):\n    {ra['reply'][:320].replace(chr(10), ' ')}")
        print(f"  B ({rb['latency_s']}s, {rb['words']}w, {rb['cited_titles']}, pe={rb['pe_available_for_cited']}):\n    {rb['reply'][:320].replace(chr(10), ' ')}")
        if rb["ev_texts"]:
            print(f"  B plot_evidence sample: {rb['ev_texts'][0][:180]}")

    out_path = REPO_ROOT / "data" / "eval" / "last_plot_evidence_ab.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"arm_a": arm_a, "arm_b": arm_b}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull A/B trace saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["1", "2", "all"], default="all")
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--safe-fraction", type=float, default=None)
    args = parser.parse_args()

    cat = load_catalog(DATA_DIR)
    min_score = args.min_score if args.min_score is not None else pe.PLOT_EVIDENCE_MIN_SCORE
    safe_fraction = args.safe_fraction if args.safe_fraction is not None else pe.SAFE_PLOT_FRACTION

    if args.phase in {"1", "all"}:
        best = run_phase1_calibration(cat)
        if args.min_score is None:
            min_score = best["min_score"]
        if args.safe_fraction is None:
            safe_fraction = best["safe_fraction"]

    if args.phase in {"2", "all"}:
        asyncio.run(run_phase2_ab(cat, min_score=min_score, safe_fraction=safe_fraction))


if __name__ == "__main__":
    main()
