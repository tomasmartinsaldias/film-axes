"""Preregistered blind evaluation (A vs B) for Genome tags in theme search (D-183, #119).

Generates:
  - <probes_dir>/theme_blind_copilot_cache.json (<= 24 cached Gemini HyDE calls)
  - <probes_dir>/theme_blind.html (blind A/B top-10 lists with random order)
  - <probes_dir>/theme_blind_key.json (key mapping + objective tag control + era stats)
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
from pathlib import Path

import numpy as np

from backend.copilot import COPILOT_FALLBACK_MODELS, COPILOT_MODEL, _build_delta_prompt, _gemini_generate_json
from backend.models import AxisMeta
from contracts.schemas import AXES, Filters
from ml.engine.catalog import POSTER_BASE_URL, load_catalog
from ml.engine.hybrid_scorer import MIN_VOTES
from ml.engine.reranker_explainer import _theme_retrieval

BLIND_SEED = 20261216
VARIANT_B_WEIGHT = 0.20

# 24 preregistered queries (D-183): 12 tone/form + 12 literal plot control
PREREGISTERED_QUERIES: list[dict[str, str]] = [
    # 12 tone / form
    {"id": "T01", "group": "tone", "query": "una película asfixiante y claustrofóbica, que te encierre con los personajes", "control_tag": "claustrophobic"},
    {"id": "T02", "group": "tone", "query": "cine contemplativo, lento y meditativo, donde importe más la atmósfera que la trama", "control_tag": "meditative"},
    {"id": "T03", "group": "tone", "query": "humor negro, sarcástico y mordaz, con sátira social", "control_tag": "dark humor"},
    {"id": "T04", "group": "tone", "query": "una experiencia onírica y surrealista, casi como una pesadilla", "control_tag": "surreal"},
    {"id": "T05", "group": "tone", "query": "cine melancólico y agridulce sobre la soledad y el paso del tiempo", "control_tag": "melancholic"},
    {"id": "T06", "group": "tone", "query": "atmósfera gótica, oscura y siniestra, con tensión creciente", "control_tag": "gothic"},
    {"id": "T07", "group": "tone", "query": "narrativa fragmentada y no lineal, que juegue con el montaje y la perspectiva", "control_tag": "nonlinear"},
    {"id": "T08", "group": "tone", "query": "cine minimalista y austero, seco y sin sentimentalismo", "control_tag": "bleak"},
    {"id": "T09", "group": "tone", "query": "estética estilizada y visualmente hipnótica, con fotografía cuidada", "control_tag": "stylized"},
    {"id": "T10", "group": "tone", "query": "tensión psicológica y paranoia, donde no se pueda confiar en nadie", "control_tag": "paranoia"},
    {"id": "T11", "group": "tone", "query": "cine absurdo y excéntrico, con situaciones delirantes", "control_tag": "absurd"},
    {"id": "T12", "group": "tone", "query": "drama íntimo y contenido, con emoción contenida y silencios", "control_tag": "understated"},
    # 12 literal plot controls
    {"id": "P01", "group": "plot", "query": "boxeo, peleas en el ring y entrenamiento", "control_tag": "boxing"},
    {"id": "P02", "group": "plot", "query": "juicio en un tribunal, abogados y jurado", "control_tag": "courtroom drama"},
    {"id": "P03", "group": "plot", "query": "western del viejo oeste con duelos y forajidos", "control_tag": "western"},
    {"id": "P04", "group": "plot", "query": "viajes en el tiempo y paradojas temporales", "control_tag": "time travel"},
    {"id": "P05", "group": "plot", "query": "mundo postapocalíptico y supervivencia tras el colapso", "control_tag": "post-apocalyptic"},
    {"id": "P06", "group": "plot", "query": "inteligencia artificial y robots que cobran conciencia", "control_tag": "artificial intelligence"},
    {"id": "P07", "group": "plot", "query": "fuga de una cárcel o vida en prisión", "control_tag": "prison"},
    {"id": "P08", "group": "plot", "query": "periodistas investigando una conspiración política", "control_tag": "journalism"},
    {"id": "P09", "group": "plot", "query": "apocalipsis zombie y supervivencia contra infectados", "control_tag": "zombie"},
    {"id": "P10", "group": "plot", "query": "artes marciales, kung fu y coreografías de pelea", "control_tag": "martial arts"},
    {"id": "P11", "group": "plot", "query": "culto religioso o secta aislada", "control_tag": "cult"},
    {"id": "P12", "group": "plot", "query": "espionaje en la Guerra Fría y agentes secretos", "control_tag": "cold war"},
]


def _load_env_key(repo_root: Path) -> str | None:
    if key := os.getenv("GEMINI_API_KEY"):
        return key.strip()
    env_file = repo_root / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text("utf-8").splitlines():
        if line.strip().startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


async def _expand_queries(
    queries: list[dict[str, str]],
    cache_path: Path,
    api_key: str,
    valid_genres: list[str],
    valid_providers: list[str],
) -> dict[str, str]:
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text("utf-8"))

    axes_meta = [AxisMeta(key=ax, pos_label=f"{ax}+", neg_label=f"{ax}-") for ax in AXES]
    models = [m.strip() for m in (COPILOT_MODEL, *COPILOT_FALLBACK_MODELS.split(",")) if m.strip()]

    for item in queries:
        qid = item["id"]
        if qid in cache and cache[qid]:
            continue
        prompt = _build_delta_prompt(item["query"], axes_meta, valid_genres, valid_providers)
        raw = None
        for model in models:
            try:
                raw = await _gemini_generate_json(prompt, api_key, model=model, timeout_s=20.0)
                break
            except Exception:
                continue
        if raw is None:
            raise RuntimeError(f"All Gemini models failed for {qid}")
        theme = (raw.get("filters") or {}).get("theme") or item["query"]
        cache[qid] = str(theme).strip()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cache


def _render_html(items: list[dict]) -> str:
    blocks = []
    for it in items:
        cols_html = []
        for list_idx, films in enumerate(it["lists"], start=1):
            cards = []
            for rank, f in enumerate(films, start=1):
                poster = (
                    f'<img src="{html.escape(f["poster_url"])}" alt="" loading="lazy" />'
                    if f["poster_url"]
                    else '<div class="no-poster">Sin póster</div>'
                )
                cards.append(
                    f'<li class="card">{poster}'
                    f'<div class="meta"><span class="rank">#{rank}</span> '
                    f'<strong>{html.escape(f["title"])}</strong> '
                    f'<span class="year">({f["year"]})</span></div></li>'
                )
            cols_html.append(f'<div class="col"><h3>Lista {list_idx}</h3><ol>{"".join(cards)}</ol></div>')
        group_label = "Tono / Forma" if it["group"] == "tone" else "Trama (Control)"
        blocks.append(
            f'<section class="q-block" data-qid="{it["id"]}">'
            f'<div class="q-head"><span class="badge">{it["id"]} · {group_label}</span>'
            f'<h2>{html.escape(it["query"])}</h2></div>'
            f'<div class="cols">{"".join(cols_html)}</div>'
            f'<div class="vote">Preferencia: [ ] Lista 1 &nbsp;&nbsp; [ ] Lista 2 &nbsp;&nbsp; [ ] Empate</div>'
            f'</section>'
        )

    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Evaluación ciega de temas — A vs B (#119)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #111; color: #eee; margin: 24px auto; max-width: 1120px; padding: 0 16px; }}
  h1 {{ font-size: 1.5rem; margin-bottom: 4px; }}
  .sub {{ color: #aaa; margin-bottom: 24px; font-size: 0.95rem; }}
  .q-block {{ border: 1px solid #2b2b2b; border-radius: 10px; padding: 16px; margin-bottom: 24px; background: #181818; }}
  .q-head h2 {{ margin: 6px 0 12px; font-size: 1.15rem; }}
  .badge {{ font-size: 0.78rem; background: #2c2c2c; color: #ddd; padding: 3px 8px; border-radius: 4px; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .col h3 {{ margin: 0 0 8px; font-size: 0.95rem; color: #bbb; }}
  ol {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
  .card {{ display: flex; align-items: center; gap: 10px; background: #202020; padding: 6px 8px; border-radius: 6px; }}
  .card img, .no-poster {{ width: 38px; height: 57px; object-fit: cover; border-radius: 4px; flex-shrink: 0; background: #2a2a2a; }}
  .no-poster {{ display: flex; align-items: center; justify-content: center; font-size: 0.6rem; color: #777; text-align: center; }}
  .meta {{ font-size: 0.9rem; line-height: 1.3; }}
  .rank {{ color: #888; font-variant-numeric: tabular-nums; }}
  .year {{ color: #999; }}
  .vote {{ margin-top: 12px; padding-top: 10px; border-top: 1px solid #262626; font-size: 0.9rem; color: #ccc; }}
  @media (max-width: 760px) {{ .cols {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<h1>Evaluación ciega: búsqueda por tema (Lista 1 vs Lista 2)</h1>
<p class="sub">24 consultas prerregistradas (12 de tono/forma + 12 de trama literal). El orden de Lista 1 y Lista 2 es aleatorio por consulta.</p>
{"".join(blocks)}
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run preregistered blind evaluation for theme Genome tags.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--probes-dir", type=Path, default=Path("data/artifacts/probes"))
    parser.add_argument("--weight", type=float, default=VARIANT_B_WEIGHT)
    args = parser.parse_args()

    cat = load_catalog(args.data_dir)
    genres = sorted({g for gs in cat.df["genres"].to_list() for g in (gs or [])})
    providers = sorted({p for ps in cat.df["providers"].to_list() for p in (ps or [])})

    api_key = _load_env_key(args.data_dir.parent.parent if args.data_dir.name == "artifacts" else Path("."))
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

    cache_path = args.probes_dir / "theme_blind_copilot_cache.json"
    expanded = asyncio.run(_expand_queries(PREREGISTERED_QUERIES, cache_path, api_key, genres, providers))

    with np.load(args.data_dir / "genome_full.npz", allow_pickle=False) as g:
        if not (cat.df["tconst"].to_numpy() == g["tconst"]).all():
            raise ValueError("tconst order mismatch between catalog_7axes.parquet and genome_full.npz")
        raw_tags = [str(t) for t in g["tags"].tolist()]
        tag_to_col = {t: i for i, t in enumerate(raw_tags)}
        raw_vals = g["values"].astype(np.float32)
        has_real = np.asarray(g["has_real"], dtype=bool)

    rec_mask = cat.df["num_votes"].to_numpy() >= MIN_VOTES
    rec_rows = np.flatnonzero(rec_mask)
    years = cat.df["year"].to_numpy()
    titles = cat.df["title"].to_list()
    posters = cat.df["poster_path"].to_list()
    tconsts = cat.df["tconst"].to_list()

    rng = np.random.default_rng(BLIND_SEED)
    html_items = []
    key_records = []

    a_2019, b_2019, a_imp, b_imp = [], [], [], []
    ctrl_a_tone, ctrl_b_tone, ctrl_a_plot, ctrl_b_plot = [], [], [], []

    for item in PREREGISTERED_QUERIES:
        qid = item["id"]
        theme_text = expanded[qid]
        f = Filters(theme=theme_text)
        _, _, rel_a = _theme_retrieval(cat, f, rec_mask, genome_weight=0.0)
        _, _, rel_b = _theme_retrieval(cat, f, rec_mask, genome_weight=args.weight)
        assert rel_a is not None and rel_b is not None

        top20_a = rec_rows[np.argsort(-rel_a[rec_rows], kind="stable")[:20]]
        top20_b = rec_rows[np.argsort(-rel_b[rec_rows], kind="stable")[:20]]
        top10_a = top20_a[:10]
        top10_b = top20_b[:10]

        a_2019.append(float((years[top20_a] >= 2019).mean() * 100))
        b_2019.append(float((years[top20_b] >= 2019).mean() * 100))
        a_imp.append(float((~has_real[top20_a]).mean() * 100))
        b_imp.append(float((~has_real[top20_b]).mean() * 100))

        def _cards(rows_arr: np.ndarray) -> list[dict]:
            out = []
            for r in rows_arr.tolist():
                p = posters[r]
                out.append({
                    "tconst": tconsts[r],
                    "title": titles[r],
                    "year": int(years[r]),
                    "poster_url": POSTER_BASE_URL + p if p else None,
                })
            return out

        cards_a, cards_b = _cards(top10_a), _cards(top10_b)
        flip = bool(rng.integers(0, 2))
        lists = [cards_b, cards_a] if flip else [cards_a, cards_b]
        order = ["B", "A"] if flip else ["A", "B"]

        ctrl_tag = item["control_tag"]
        ctrl_col = tag_to_col.get(ctrl_tag)
        ctrl_a_val = ctrl_b_val = None
        if ctrl_col is not None:
            real_a = [r for r in top10_a.tolist() if has_real[r]]
            real_b = [r for r in top10_b.tolist() if has_real[r]]
            if real_a:
                ctrl_a_val = float(raw_vals[real_a, ctrl_col].mean())
            if real_b:
                ctrl_b_val = float(raw_vals[real_b, ctrl_col].mean())
            if ctrl_a_val is not None and ctrl_b_val is not None:
                if item["group"] == "tone":
                    ctrl_a_tone.append(ctrl_a_val)
                    ctrl_b_tone.append(ctrl_b_val)
                else:
                    ctrl_a_plot.append(ctrl_a_val)
                    ctrl_b_plot.append(ctrl_b_val)

        html_items.append({"id": qid, "group": item["group"], "query": item["query"], "lists": lists})
        key_records.append({
            "id": qid,
            "group": item["group"],
            "query": item["query"],
            "expanded_theme": theme_text,
            "list_order": order,
            "control_tag": ctrl_tag,
            "control_tag_real_mean_A": ctrl_a_val,
            "control_tag_real_mean_B": ctrl_b_val,
        })

    args.probes_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.probes_dir / "theme_blind.html"
    key_path = args.probes_dir / "theme_blind_key.json"
    html_path.write_text(_render_html(html_items), encoding="utf-8")

    summary = {
        "seed": BLIND_SEED,
        "variant_b_weight": args.weight,
        "era_bias_top20": {
            "A_2019plus_pct": round(float(np.mean(a_2019)), 2),
            "B_2019plus_pct": round(float(np.mean(b_2019)), 2),
            "A_imputed_pct": round(float(np.mean(a_imp)), 2),
            "B_imputed_pct": round(float(np.mean(b_imp)), 2),
        },
        "objective_tag_control_real_only": {
            "tone_n": len(ctrl_a_tone),
            "tone_mean_A": round(float(np.mean(ctrl_a_tone)), 4) if ctrl_a_tone else None,
            "tone_mean_B": round(float(np.mean(ctrl_b_tone)), 4) if ctrl_b_tone else None,
            "plot_n": len(ctrl_a_plot),
            "plot_mean_A": round(float(np.mean(ctrl_a_plot)), 4) if ctrl_a_plot else None,
            "plot_mean_B": round(float(np.mean(ctrl_b_plot)), 4) if ctrl_b_plot else None,
            "all_mean_A": round(float(np.mean(ctrl_a_tone + ctrl_a_plot)), 4),
            "all_mean_B": round(float(np.mean(ctrl_b_tone + ctrl_b_plot)), 4),
        },
        "queries": key_records,
    }
    key_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {html_path} and {key_path}")
    print("Era bias top-20:", summary["era_bias_top20"])
    print("Objective control:", summary["objective_tag_control_real_only"])


if __name__ == "__main__":
    main()
