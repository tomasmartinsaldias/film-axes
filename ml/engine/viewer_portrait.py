"""Layer 2 of the viewer portrait (D-255, D-258): the template fixes the items; the LLM only rewrites name and description.

template_portrait -> portrait_items -> portrait_prompt -> generate (injected, no network here) -> validate_portrait.
An item the LLM omits, mangles or fills with a foreign film title keeps the template text, so coverage is guaranteed.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from typing import Any, Callable

from contracts.schemas import EvidenceFact, PortraitDrift, PortraitItem, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import Catalog

MAX_COMPACT_CHARS = 12_000
MAX_ITEMS = 12
SURPRISE_OVERLAP = 0.5
FRANCHISE_SHARE = 0.5

_KIND_RANK = ["summary", "cut", "calibration", "extremes", "taste", "choice", "crew", "words", "drift", "surprise",
              "consensus", "obsession", "watchlist"]  # budget trimming drops from the end first
_DROP = {"diff_ci", "baseline_n", "tconsts", "examples", "candidates", "indicators_used", "ci", "effect_ci", "beta",
         "beta_ci", "space", "step1_method", "pole_note", "explained_variance", "explained_variance_total", "scope",
         "component", "p", "q", "predicted", "y", "quotes", "counts", "min_votes", "min_films", "skipped", "undated",
         "top_languages_previous", "top_languages_catalog", "unit", "n_dropped", "baseline", "bh_q", "alpha"}
_DRIFT_LABEL = {"votes_pct": "películas populares", "franchise": "franquicias", "language": "cine en inglés", "runtime": "películas largas"}
_DECADE_DROP = {"current", "previous", "user", "catalog"}


def _r(x: float, nd: int = 2):
    return round(float(x), nd)


def _cut(s: str, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _title_year(cat: Catalog, tconst: str) -> tuple[str | None, int | None]:
    i = cat.idx.get(tconst)
    if i is None or "title" not in cat.df.columns:
        return None, None
    year = cat.df["year"][i] if "year" in cat.df.columns else None
    return cat.df["title"][i], (int(year) if year is not None else None)


def _film(cat: Catalog, tconst: str, rating=None) -> dict:
    title, year = _title_year(cat, tconst)
    return {"tconst": tconst, "title": title, "year": year, "rating": rating}


def _clean(x: Any, cat: Catalog, drop: set[str], cap: int = 8):
    if isinstance(x, dict):
        out = {k: _clean(v, cat, drop, 20 if k == "words" else cap) for k, v in x.items() if k not in drop}
        if "tconst" in out and "title" not in out:
            out.update({k: v for k, v in _film(cat, out["tconst"]).items() if k != "rating" and v is not None})
        return out
    if isinstance(x, (list, tuple)):
        return [_clean(v, cat, drop, cap) for v in x[:cap]]
    if isinstance(x, float):
        return _r(x)
    return _cut(x, 120) if isinstance(x, str) else x


def _fact_values(f: EvidenceFact, cat: Catalog) -> dict:
    v = f.values
    if f.id == "E8.bursts":  # the portrait speaks about the current stage (D-256)
        v = {**v, "bursts": _stage_bursts(v)}
    elif f.id == "E8.rewatches" and "count_current_stage" in v:
        v = {**v, "count": v["count_current_stage"]}
    if f.kind == "cut":
        acc = next((c for c in v.get("candidates", []) if c.get("accepted")), {})
        v = {"accepted": v.get("accepted"), "cut_date": v.get("cut_date"), "changes": acc.get("changes")}
    drop = _DROP | (_DECADE_DROP if f.id.endswith(".decade") else set())
    return _clean(v, cat, drop)


def _stage_bursts(v: dict) -> list[dict]:
    """Current-stage bursts, collections first; a burst sharing >= 50 % of the smaller one's films with a kept one is dropped."""
    cand = [b for b in v.get("bursts", []) if b.get("in_current_stage", True)]
    cand.sort(key=lambda b: b.get("type") != "collection")  # stable
    kept: list[dict] = []
    for b in cand:
        ts = set(b.get("tconsts") or [])
        if not any(ts and (k_ts := set(k.get("tconsts") or [])) and len(ts & k_ts) >= 0.5 * min(len(ts), len(k_ts)) for k in kept):
            kept.append(b)
    return kept


def _old_stage(f: EvidenceFact) -> set[str]:
    """Films that only belong to bursts before the current stage (E8.bursts)."""
    if f.id != "E8.bursts":
        return set()
    bursts = f.values.get("bursts", [])
    keep = {t for b in bursts if b.get("in_current_stage", True) for t in b.get("tconsts", [])}
    return {t for b in bursts if not b.get("in_current_stage", True) for t in b.get("tconsts", [])} - keep


def _fact_films(f: EvidenceFact) -> set[str]:
    return {x.tconst for x in f.films}


def _surprise_redundant(ev: ViewerEvidence) -> bool:
    other = {t for f in ev.facts if f.id.startswith(("E3.", "E7.")) for t in _fact_films(f)}
    for f in ev.facts:
        if f.kind == "surprise":
            ts = _fact_films(f)
            if ts and len(ts & other) / len(ts) > SURPRISE_OVERLAP:
                return True
    return False


def compact_evidence(evidence: ViewerEvidence, cat: Catalog, budget: int = MAX_COMPACT_CHARS) -> dict:
    """Small deterministic JSON for the LLM; trims films per fact, then low-value facts, never a whole kind."""
    skip_surprise = _surprise_redundant(evidence)
    facts = [f for f in evidence.facts if not (skip_surprise and f.kind == "surprise")]
    base = [(f, _fact_values(f, cat)) for f in facts]

    def build(films_cap: int, kept: list[int]) -> dict:
        out = []
        for i in kept:
            f, vals = base[i]
            d = {"id": f.id, "kind": f.kind, "n": f.n, "values": vals}
            if f.films and films_cap:
                old = _old_stage(f)
                d["films"] = [_film(cat, x.tconst, x.rating) for x in f.films if x.tconst not in old][:films_cap]
            out.append(d)
        return {"n_history": evidence.n_history, "cut_date": str(evidence.cut_date) if evidence.cut_date else None,
                "facts": out}

    size = lambda c: len(json.dumps(c, ensure_ascii=False))  # noqa: E731
    kept = list(range(len(base)))
    for cap in (6, 4, 3, 2, 1, 0):
        if size(c := build(cap, kept)) <= budget:
            return c
    rank = lambda i: _KIND_RANK.index(base[i][0].kind) if base[i][0].kind in _KIND_RANK else len(_KIND_RANK)  # noqa: E731
    while size(c := build(0, kept)) > budget:
        kinds = [base[i][0].kind for i in kept]
        droppable = [i for i in kept if kinds.count(base[i][0].kind) > 1]
        if not droppable:
            break
        kept.remove(max(droppable, key=lambda i: (rank(i), i)))
    return c


# ---------------------------------------------------------------- template

_DECADES = {"<1960": ("anterior a 1960", 0, 1959), "1960-79": ("de 1960 a 1979", 1960, 1979),
            "1980-99": ("de 1980 a 1999", 1980, 1999), "2000-09": ("de los 2000", 2000, 2009),
            "2010-19": ("de los 2010", 2010, 2019), ">=2020": ("de 2020 en adelante", 2020, 9999)}


def _decade_films(f: EvidenceFact, cat: Catalog, bucket: str) -> list[str]:
    """Only the fact's films released inside the named decade range (the fact's films are not about one decade)."""
    lo, hi = _DECADES[bucket][1:] if bucket in _DECADES else (None, None)
    return [x.tconst for x in f.films if lo is not None and (y := _title_year(cat, x.tconst)[1]) is not None and lo <= y <= hi]


def _order(items: list[PortraitItem]) -> list[PortraitItem]:
    """Firm before tentative; within each, strength descending (None last)."""
    return sorted(items, key=lambda i: (i.tentative, i.strength is None, -(i.strength or 0)))

def _films_txt(f: EvidenceFact, cat: Catalog, k: int = 3) -> str:
    parts = []
    for x in f.films[:k]:
        title, year = _title_year(cat, x.tconst)
        if title:
            parts.append(f"{title}{f' ({year})' if year else ''}" + (f" {x.rating:g}" if x.rating is not None else ""))
    return ", ".join(parts)


def _item(name, desc, facts: list[EvidenceFact], strength=None, tentative=False, k: int = 5, films=None) -> PortraitItem:
    films = list(dict.fromkeys(films if films is not None else [x.tconst for f in facts for x in f.films]))[:k]
    return PortraitItem(name=_cut(name, 80), description=_cut(desc, 400), evidence_ids=[f.id for f in facts][:10],
                        films=films, strength=None if strength is None else min(1.0, max(0.0, _r(strength))),
                        tentative=tentative)


def _crew_item(f: EvidenceFact, cat: Catalog) -> PortraitItem:
    v = f.values
    who = v.get("name") or v.get("person_id", "esa persona")
    fr = v.get("top_franchise")
    above = v.get("direction") == "above"
    tentative = v.get("tier") in ("probable", "hint")
    side = "por encima" if above else "por debajo"
    films = _films_txt(f, cat)
    note = ""
    if (v.get("top_franchise_share") or 0) >= FRANCHISE_SHARE:
        note = f" Casi todas son de {'la franquicia ' + fr if fr else 'una misma franquicia'}, así que pesa más la franquicia que la persona."
    if tentative:
        desc = f"Parece que puntuás {side} de tu propio promedio las películas con {who}: {films}.{note} ¿Es así?"
    else:
        desc = f"Puntuás {side} de tu propio promedio las películas con {who}: {films}.{note}"
    name = f"Franquicia {fr}" if fr and note else str(who)
    return _item(name, desc, [f], abs(v.get("effect") or 0) * 2, tentative)


def template_portrait(evidence: ViewerEvidence, cat: Catalog) -> ViewerPortrait:
    F = {f.id: f for f in evidence.facts}
    kind = lambda k: [f for f in evidence.facts if f.kind == k]  # noqa: E731
    facets: list[PortraitItem] = []; repels: list[PortraitItem] = []; choices: list[PortraitItem] = []
    toward: list[PortraitItem] = []; away: list[PortraitItem] = []; blind: list[PortraitItem] = []

    taste_tags: set[str] = set()
    for f in kind("taste"):
        v = f.values
        if "tags_positive" not in v:
            continue
        tags = v["tags_positive"][:4]
        taste_tags |= set(tags)
        likes = v.get("sign") == "likes"
        desc = f"Entre lo que ves, puntuás más {'alto' if likes else 'bajo'} las películas con {', '.join(tags)}; por ejemplo {_films_txt(f, cat)}."
        (facets if likes else repels).append(_item(", ".join(tags[:3]), desc, [f], abs(v.get("r") or 0)))
    s = F.get("E5.taste.summary")
    if s and s.values.get("n_facets") == 0 and s.n:
        facets.append(_item("Gusto parejo", "Dentro de lo que elegís ver, te gusta parejo: ningún tipo de película se separa del resto en tus notas.", [s], 0.3))

    for f in kind("crew"):
        if f.id.startswith("E11.crew."):
            (facets if f.values.get("direction") == "above" else repels).append(_crew_item(f, cat))
    for fid, side, label in (("E3.favorites", facets, "Tus notas más altas"), ("E3.rejections", repels, "Tus notas más bajas")):
        if fid in F:
            side.append(_item(label, f"{label} de la etapa actual: {_films_txt(F[fid], cat, 4)}.", [F[fid]]))
    if "E9.words" in F:
        w = F["E9.words"].values.get("words", [])
        facets.append(_item("Lo que escribís cuando algo te marca", f"Palabras que repetís en tus reseñas: {', '.join(map(str, w[:8]))}.", [F["E9.words"]]))
    if "E6.surprises" in F:
        v = F["E6.surprises"].values
        if v.get("more_than_expected"):
            facets.append(_item("Te gustaron más de lo esperado", f"Películas que puntuaste más alto de lo que tu gusto predecía: {_films_txt(F['E6.surprises'], cat, 3)}.", [F["E6.surprises"]]))
        if v.get("less_than_expected"):
            repels.append(_item("Te gustaron menos de lo esperado", "Películas que puntuaste más bajo de lo que tu gusto predecía.", [F["E6.surprises"]]))
    for fid, label, side in (("E7.above_consensus", "por encima", facets), ("E7.below_consensus", "por debajo", repels)):
        if fid in F and F[fid].values.get("gaps"):
            gaps = F[fid].values["gaps"][:3]
            txt = ", ".join(f"{g.get('title') or g['tconst']} {g['rating']:g}" for g in gaps)
            side.append(_item(f"Puntuás {label} del consenso", f"Puntuás {label} de la nota general de IMDb: {txt}.", [F[fid]]))

    for f in kind("choice"):
        v = f.values
        base = "que películas igual de populares y de la misma época"
        if f.id.startswith("E5.choice.c") and "terms_toward" in v:
            more = v["terms_toward"][:5]
            shared = bool(set(more) & taste_tags)
            d = f"Ves más películas del tipo {', '.join(more)} {base}."
            choices.append(_item("Ves más: " + ", ".join(more[:3]), d, [f], abs(v.get("d") or 0) + (0.2 if shared else 0)))
        elif f.id == "E4.choice.decade":
            for b, diff in zip(v.get("buckets", []), v.get("diff", [])):
                if b in v.get("significant_buckets", []) and b in _DECADES:
                    lab = _DECADES[b][0]
                    (choices if diff > 0 else blind).append(_item(
                        f"{'Ves más' if diff > 0 else 'Ves menos'} cine {lab}",
                        f"Ves {'más' if diff > 0 else 'menos'} cine {lab} que el catálogo en general.", [f], abs(diff),
                        films=_decade_films(f, cat, b)))
        elif f.id == "E4.choice.votes_pct" and v.get("significant"):
            pop = v["diff"] > 0
            choices.append(_item("Películas " + ("muy vistas" if pop else "poco vistas"),
                                 f"Elegís películas {'más' if pop else 'menos'} populares que el catálogo en general.", [f], abs(v["diff"]), films=[]))
    for f in kind("obsession"):
        if f.id == "E8.bursts":
            allb = _stage_bursts(f.values)
            colls = [set(b.get("tconsts") or []) for b in allb if b.get("type") == "collection"]
            keep = [b for b in allb if b.get("type") == "collection" or not any(set(b.get("tconsts") or []) <= c for c in colls)]
            for b in keep[:3]:
                choices.append(_item(f"Maratón: {b['name']}", f"Viste {b['count']} películas de {b['name']} entre {b['start']} y {b['end']}.", [f], 0.5, films=b.get("tconsts")))
        elif f.id == "E8.rewatches" and f.values.get("count_current_stage", f.values.get("count")):
            n = f.values.get("count_current_stage", f.values.get("count"))
            choices.append(_item("Volvés a ver películas", f"En la etapa actual volviste a ver {n} películas: {_films_txt(f, cat, 3)}.", [f], 0.4))
    if "E10.rabbit_holes" in F and F["E10.rabbit_holes"].values.get("count"):
        choices.append(_item("Tu watchlist sigue lo que ves", f"Después de ver una película sumás parecidas a tu watchlist ({F['E10.rabbit_holes'].values['count']} veces).", [F["E10.rabbit_holes"]], 0.4))

    for f in kind("drift"):
        v = f.values
        if f.id == "E4.drift.decade":
            for b, diff in zip(v.get("buckets", []), v.get("diff", [])):
                if b in v.get("significant_buckets", []) and b in _DECADES:
                    lab = _DECADES[b][0]
                    (toward if diff > 0 else away).append(_item(f"{'Más' if diff > 0 else 'Menos'} cine {lab}", f"En la etapa actual ves {'más' if diff > 0 else 'menos'} cine {lab} que antes.", [f], abs(diff), films=_decade_films(f, cat, b)))
        elif v.get("significant") and "diff" in v and f.id.startswith("E4.drift."):
            label = _DRIFT_LABEL.get(f.id.split(".")[-1], f.id.split(".")[-1])
            up = v["diff"] > 0
            (toward if up else away).append(_item(f"{'Más' if up else 'Menos'} {label}", f"En la etapa actual ves {'más' if up else 'menos'} {label} que en la anterior.", [f], min(1, abs(v["diff"])), films=[]))
    sh = F.get("E1.calibration.shift")
    if sh and sh.values.get("significant"):
        up = sh.values["diff"] > 0
        (toward if up else away).append(_item("Notas más " + ("altas" if up else "bajas"), f"Tu nota promedio pasó de {sh.values['mean_previous']:.2f} a {sh.values['mean_current']:.2f}.", [sh], min(1, abs(sh.values["diff"])), films=[]))
    ag = F.get("E7.agreement_by_stage")
    ch = ag.values.get("change") if ag else None
    if ch and ch.get("significant"):
        up = ch["value"] > 0
        cur, prev = ag.values["current"]["spearman"], ag.values["previous"]["spearman"]
        (toward if up else away).append(_item("Coincidís " + ("más" if up else "menos") + " con IMDb",
            f"Tu acuerdo con las notas de IMDb (correlación de Spearman) pasó de {prev:.2f} en la etapa anterior a {cur:.2f} en la actual.",
            [ag], min(1, abs(ch["value"])), films=[]))

    cap = lambda xs: _order(xs)[:MAX_ITEMS]  # noqa: E731
    p = ViewerPortrait(facets=cap(facets), repels=cap(repels), choices=cap(choices), blind_spots=cap(blind),
                       drift=PortraitDrift(toward=cap(toward), away=cap(away)),
                       vocabulary=_vocab(evidence)[:50], source="template")
    return p.model_copy(update={"summary": _summary(p)})


# ---------------------------------------------------------------- LLM arm

def _keyed(p: ViewerPortrait) -> list[tuple[str, str, PortraitItem]]:
    """(section, stable id, item) in template order; id = section + first cited fact, '#n' on repeats."""
    secs = (("facets", p.facets), ("repels", p.repels), ("choices", p.choices), ("drift.toward", p.drift.toward),
            ("drift.away", p.drift.away), ("blind_spots", p.blind_spots))
    seen: Counter = Counter()
    out = []
    for sec, items in secs:
        for it in items:
            base = f"{sec}.{it.evidence_ids[0]}"
            seen[base] += 1
            out.append((sec, base if seen[base] == 1 else f"{base}#{seen[base]}", it))
    return out


def portrait_items(evidence: ViewerEvidence, cat: Catalog, tmpl: ViewerPortrait | None = None) -> list[dict]:
    """What the LLM sees: the template's fixed items with their facts (compact values) and films (title, year, rating)."""
    tmpl = tmpl or template_portrait(evidence, cat)
    by_id = {f.id: f for f in evidence.facts}
    out = []
    for sec, iid, it in _keyed(tmpl):
        facts = [by_id[i] for i in it.evidence_ids if i in by_id]
        rating = {x.tconst: x.rating for f in facts for x in f.films}
        old = set().union(*(_old_stage(f) for f in facts)) if facts else set()
        ts = list(dict.fromkeys(it.films + [x.tconst for f in facts for x in f.films[:4] if x.tconst not in old]))[:8]
        out.append({"id": iid, "section": sec, "tentative": it.tentative, "borrador": {"name": it.name, "description": it.description},
                    "hechos": [{"id": f.id, "kind": f.kind, "values": _fact_values(f, cat)} for f in facts],
                    "peliculas": [_film(cat, t, rating.get(t)) for t in ts]})
    return out


def portrait_prompt(items: list[dict]) -> str:
    return (
        "Sos un analista de cine. Recibís los ítems de un retrato de espectador, ya decididos: cada uno con su sección, los hechos "
        "medidos que lo respaldan, las películas con su nota y un borrador. Para cada ítem escribí un nombre (hasta 80 caracteres) y "
        "una descripción (hasta 400) en castellano rioplatense, hablándole de vos, apoyada solo en esos hechos y en esas películas; "
        "no menciones otras películas. Si tentative es true, planteala como pregunta para que la persona confirme; si es false, "
        "afirmala. Lo que elige ver se compara con el catálogo, nunca con otras personas: en los hechos E5.choice.* contra películas "
        "igual de populares y de la misma época, y en los demás contra el catálogo en general. En los ítems de gusto y de elección "
        "(hechos E5.*) el nombre lo ponés vos: nombrá el rasgo a partir de sus tags y sus películas. Respondé un objeto JSON "
        "{id: {\"name\", \"description\"}} con todos los ids.\n\nÍtems:\n" + json.dumps(items, ensure_ascii=False))


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    return " " + re.sub(r"[^a-z0-9]+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip() + " "


def _strings(x: Any, keys: tuple[str, ...]) -> set[str]:
    out: set[str] = set()
    if isinstance(x, dict):
        for k, v in x.items():
            if k in keys and isinstance(v, str):
                out.add(v)
            else:
                out |= _strings(v, keys)
    elif isinstance(x, list):
        for v in x:
            out |= _strings(v, keys)
    return out


def _vocab(evidence: ViewerEvidence) -> list[str]:
    words = next((f.values.get("words", []) for f in evidence.facts if f.id == "E9.words"), [])
    return [w for w in (x if isinstance(x, str) else str(x.get("word", "")) if isinstance(x, dict) else "" for x in words) if w][:50]


def _summary(p: ViewerPortrait) -> str:
    """Second person, strongest first, tentative items only as a separate "to confirm" tail, never asserted."""
    even = any(i.evidence_ids == ["E5.taste.summary"] for i in p.facets)
    firm = lambda xs: list(dict.fromkeys(i.name for i in _order(xs) if not i.tentative and i.evidence_ids != ["E5.taste.summary"]))[:4]  # noqa: E731
    parts = [(lab, firm(items)) for lab, items in (
        ("Te gusta", p.facets), ("Puntuás más bajo", p.repels), ("Elegís ver", p.choices),
        ("Te movés hacia", p.drift.toward), ("Te alejás de", p.drift.away))]
    out = [f"{lab}: {'; '.join(n)}." for lab, n in parts if n]
    if even:
        out.insert(0, "Dentro de lo que elegís ver, te gusta parejo.")
    tent = list(dict.fromkeys(i.name for sec in (p.facets, p.repels) for i in sec if i.tentative))[:4]
    if tent:
        out.append(f"A confirmar: {'; '.join(tent)}.")
    return _cut(" ".join(out), 800)


def _rebuild(tmpl: ViewerPortrait, repl: dict[str, tuple[str, str]]) -> ViewerPortrait:
    sec: dict[str, list[PortraitItem]] = {}
    for s_, iid, it in _keyed(tmpl):
        sec.setdefault(s_, []).append(it.model_copy(update=dict(zip(("name", "description"), repl[iid]))) if iid in repl else it)
    p = tmpl.model_copy(update={"facets": sec.get("facets", []), "repels": sec.get("repels", []), "choices": sec.get("choices", []),
                                "blind_spots": sec.get("blind_spots", []),
                                "drift": PortraitDrift(toward=sec.get("drift.toward", []), away=sec.get("drift.away", [])),
                                "source": "llm" if repl else "template"})
    return p.model_copy(update={"summary": _summary(p)})


def validate_portrait(raw: Any, evidence: ViewerEvidence, cat: Catalog) -> tuple[ViewerPortrait, list[dict]]:
    """Template items with the LLM's name/description where they hold; discards say why an item kept the template text.

    A text is rejected if it names a film title from the package that is not among that item's own films/facts, if it
    leaves the item's tentative/firm tone (a firm item never says "parece que"), or if it is missing or empty.
    """
    tmpl = template_portrait(evidence, cat)
    items = portrait_items(evidence, cat, tmpl)
    if isinstance(raw, list):
        raw = {x.get("id"): x for x in raw if isinstance(x, dict)}
    raw = raw if isinstance(raw, dict) else {}
    package = {t for f in compact_evidence(evidence, cat)["facts"] for t in
               _strings(f, ("title",))}
    discards: list[dict] = []
    repl: dict[str, tuple[str, str]] = {}
    for it in items:
        r = raw.get(it["id"])
        name, desc = (r.get("name"), r.get("description")) if isinstance(r, dict) else (None, None)
        if r is None:
            discards.append({"item_id": it["id"], "reason": "no_devuelto"})
            continue
        if not (isinstance(name, str) and isinstance(desc, str) and name.strip() and desc.strip()):
            discards.append({"item_id": it["id"], "reason": "item_invalido"})
            continue
        name, desc = _cut(name, 80), _cut(desc, 400)
        text = _norm(name + " " + desc)
        own = _norm(" | ".join(_strings(it["peliculas"], ("title",)) | _strings(it["hechos"], ("title", "top_franchise", "name"))))
        foreign = [t for t in sorted(package) if len(_norm(t).strip()) >= 4 and _norm(t) in text and _norm(t) not in own]
        if foreign:
            discards.append({"item_id": it["id"], "reason": "titulo_ajeno", "detail": foreign[0]})
        elif not it["tentative"] and " parece que " in text:
            discards.append({"item_id": it["id"], "reason": "tono_incorrecto"})
        else:
            repl[it["id"]] = (name, desc)
    discards += [{"item_id": str(k), "reason": "item_extra"} for k in raw if k not in {i["id"] for i in items}]
    return _rebuild(tmpl, repl), discards


def build_portrait(evidence: ViewerEvidence, cat: Catalog, *,
                   generate: Callable[[str], dict] | None = None) -> ViewerPortrait:
    """`generate(prompt) -> {item_id: {name, description}}` is injected by the caller (no network here); failure -> template."""
    tmpl = template_portrait(evidence, cat)
    if generate is not None:
        try:
            return validate_portrait(generate(portrait_prompt(portrait_items(evidence, cat, tmpl))), evidence, cat)[0]
        except Exception:
            pass
    return tmpl
