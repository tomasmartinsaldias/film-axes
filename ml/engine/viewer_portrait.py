"""Layer 2 of the viewer portrait (D-255, D-258): the whole portrait is deterministic (the template, summary included).

The LLM does one thing: define the viewer's archetype from their firm evidence and name the E5 components. A failed
validation leaves archetype=None and the tag-list names; it never touches the rest of the portrait.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from typing import Any, Callable

from contracts.schemas import EvidenceFact, PortraitDrift, PortraitItem, ViewerContext, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import Catalog

log = logging.getLogger(__name__)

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


def _crew_item(f: EvidenceFact, cat: Catalog, past: bool = False) -> PortraitItem:
    v = f.values
    who = v.get("name") or v.get("person_id", "esa persona")
    fr = v.get("top_franchise")
    above = v.get("direction") == "above"
    tentative = v.get("tier") in ("probable", "hint")
    side = "por encima" if above else "por debajo"
    films = _films_txt(f, cat)
    note = ""
    if (v.get("top_franchise_share") or 0) >= FRANCHISE_SHARE:
        note = f" Casi todas son de {'la franquicia ' + fr if fr else 'una misma franquicia'}, así que {'pesaba' if past else 'pesa'} más la franquicia que la persona."
    verb = "puntuabas" if past else "puntuás"
    if tentative:
        desc = f"Parece que {verb} {side} de tu propio promedio las películas con {who}: {films}.{note} {'¿Era así?' if past else '¿Es así?'}"
    else:
        desc = f"{verb.capitalize()} {side} de tu propio promedio las películas con {who}: {films}.{note}"
    name = f"Franquicia {fr}" if fr and note else str(who)
    return _item(name, desc, [f], abs(v.get("effect") or 0) * 2, tentative)


def _franchise_item(fs: list[EvidenceFact], cat: Catalog, past: bool = False) -> PortraitItem:
    """People of the same franchise (share >= 0.5) are one item: the franchise, with the people named in the text."""
    fr = fs[0].values["top_franchise"]
    people = [str(f.values.get("name") or f.values.get("person_id")) for f in fs]
    who = ", ".join(people[:-1]) + " y " + people[-1]
    up = fs[0].values.get("direction") == "above"
    tentative = all(f.values.get("tier") in ("probable", "hint") for f in fs)
    films = list(dict.fromkeys(x.tconst for f in fs for x in f.films))[:5]
    shown = list({x.tconst: x for f in fs for x in f.films[:2]}.values())  # two per person, each film once
    txt = _films_txt(fs[0].model_copy(update={"films": shown}), cat, len(shown))
    move = ("subía" if up else "bajaba") if past else ("sube" if up else "baja")
    core = f"tu nota {move} con {who}, pero casi todas sus películas {'eran' if past else 'son'} de la franquicia {fr}: {txt}"
    desc = f"Parece que {core}. {'¿Era así?' if past else '¿Es así?'}" if tentative else f"{core[0].upper()}{core[1:]}."
    return _item(f"Franquicia {fr}", desc, fs, max(abs(f.values.get("effect") or 0) for f in fs) * 2, tentative, films=films)


def template_portrait(evidence: ViewerEvidence, cat: Catalog, *, past: bool = False) -> ViewerPortrait:
    """`past=True` writes the portrait of an earlier stage (D-262): same facts and rules, past tense."""
    say = lambda now, then: then if past else now  # noqa: E731
    stage = say("la etapa actual", "la etapa anterior")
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
        desc = f"Entre lo que {say('ves, puntuás', 'veías, puntuabas')} más {'alto' if likes else 'bajo'} las películas con {', '.join(tags)}; por ejemplo {_films_txt(f, cat)}."
        (facets if likes else repels).append(_item(", ".join(tags[:3]), desc, [f], abs(v.get("r") or 0)))
    s = F.get("E5.taste.summary")
    if s and s.values.get("n_facets") == 0 and s.n:
        facets.append(_item("Gusto parejo", say("Dentro de lo que elegís ver, te gusta parejo: ningún tipo de película se separa del resto en tus notas.",
                                "Dentro de lo que elegías ver, te gustaba parejo: ningún tipo de película se separaba del resto en tus notas."), [s], 0.3))

    groups: dict[tuple, list[EvidenceFact]] = {}
    for f in kind("crew"):
        if f.id.startswith("E11.crew."):
            v = f.values
            fr = v.get("top_franchise") if (v.get("top_franchise_share") or 0) >= FRANCHISE_SHARE else None
            groups.setdefault((v.get("direction"), fr) if fr else (f.id,), []).append(f)  # one item per franchise, not per person
    for key, fs in groups.items():
        side = facets if fs[0].values.get("direction") == "above" else repels
        side.append(_crew_item(fs[0], cat, past) if len(fs) == 1 else _franchise_item(fs, cat, past))
    for fid, side, label in (("E3.favorites", facets, "Tus notas más altas"), ("E3.rejections", repels, "Tus notas más bajas")):
        if fid in F:
            side.append(_item(label, f"{label} de {stage}: {_films_txt(F[fid], cat, 4)}.", [F[fid]]))
    if "E9.words" in F:
        w = F["E9.words"].values.get("words", [])
        facets.append(_item(say("Lo que escribís cuando algo te marca", "Lo que escribías cuando algo te marcaba"), f"Palabras que {say('repetís', 'repetías')} en tus reseñas: {', '.join(map(str, w[:8]))}.", [F["E9.words"]]))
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
            side.append(_item(f"{say('Puntuás', 'Puntuabas')} {label} del consenso", f"{say('Puntuás', 'Puntuabas')} {label} de la nota general de IMDb: {txt}.", [F[fid]]))

    for f in kind("choice"):
        v = f.values
        base = "que películas igual de populares y de la misma época"
        if f.id.startswith("E5.choice.c") and "terms_toward" in v:
            more = v["terms_toward"][:5]
            shared = bool(set(more) & taste_tags)
            d = f"{say('Ves', 'Veías')} más películas del tipo {', '.join(more)} {base}."
            choices.append(_item(say("Ves", "Veías") + " más: " + ", ".join(more[:3]), d, [f], abs(v.get("d") or 0) + (0.2 if shared else 0)))
        elif f.id == "E4.choice.decade":
            for b, diff in zip(v.get("buckets", []), v.get("diff", [])):
                if b in v.get("significant_buckets", []) and b in _DECADES:
                    lab = _DECADES[b][0]
                    (choices if diff > 0 else blind).append(_item(
                        f"{say('Ves', 'Veías')} {'más' if diff > 0 else 'menos'} cine {lab}",
                        f"{say('Ves', 'Veías')} {'más' if diff > 0 else 'menos'} cine {lab} que el catálogo en general.", [f], abs(diff),
                        films=_decade_films(f, cat, b)))
        elif f.id == "E4.choice.votes_pct" and v.get("significant"):
            pop = v["diff"] > 0
            choices.append(_item("Películas " + ("muy vistas" if pop else "poco vistas"),
                                 f"{say('Elegís', 'Elegías')} películas {'más' if pop else 'menos'} populares que el catálogo en general.", [f], abs(v["diff"]), films=[]))
    for f in kind("obsession"):
        if f.id == "E8.bursts":
            allb = _stage_bursts(f.values)
            colls = [set(b.get("tconsts") or []) for b in allb if b.get("type") == "collection"]
            keep = [b for b in allb if b.get("type") == "collection" or not any(set(b.get("tconsts") or []) <= c for c in colls)]
            for b in keep[:3]:
                choices.append(_item(f"Maratón: {b['name']}", f"Viste {b['count']} películas de {b['name']} entre {b['start']} y {b['end']}.", [f], 0.5, films=b.get("tconsts")))
        elif f.id == "E8.rewatches" and f.values.get("count_current_stage", f.values.get("count")):
            n = f.values.get("count_current_stage", f.values.get("count"))
            choices.append(_item(say("Volvés a ver películas", "Volvías a ver películas"), f"En {stage} volviste a ver {n} películas: {_films_txt(f, cat, 3)}.", [f], 0.4))
    if "E10.rabbit_holes" in F and F["E10.rabbit_holes"].values.get("count"):
        choices.append(_item("Tu watchlist sigue lo que ves", f"Después de ver una película sumás parecidas a tu watchlist ({F['E10.rabbit_holes'].values['count']} veces).", [F["E10.rabbit_holes"]], 0.4))

    for f in kind("watchlist"):  # E10.type.c<k>: what they add to the watchlist more/less than before (tier absent = firm)
        v = f.values
        if not f.id.startswith("E10.type.c"):
            continue
        tent = v.get("tier") == "probable"
        more, less = v.get("terms_toward") or [], v.get("terms_away") or []
        if v.get("label_mismatch") or not more:  # tags do not describe it: name it by its films only
            name, core = "Lo que sumás a tu watchlist", f"agregás más películas como {_films_txt(f, cat, 3)} que antes"
        else:
            name = "Agregás más: " + ", ".join(more[:3])
            core = f"agregás más películas del tipo {', '.join(more[:5])}" + (f" y menos del tipo {', '.join(less[:3])}" if less else "") + " que antes"
            core += f" ({_films_txt(f, cat, 3)})" if f.films else ""
        choices.append(_item(name, f"Parece que {core}. ¿Es así?" if tent else f"{core[0].upper()}{core[1:]}.", [f], abs(v.get("d") or 0), tentative=tent))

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
    return p.model_copy(update={"summary": _summary(p, past)})


# ---------------------------------------------------------------- LLM arm: the archetype

def archetype_input(evidence: ViewerEvidence, cat: Catalog) -> dict:
    """Only what defines the person most, with firm evidence: favorites, E5 components, firm crew, words, current-stage binges."""
    by_id = {f.id: f for f in evidence.facts}

    def films(f: EvidenceFact, k: int = 5, only: list[str] | None = None) -> list[dict]:
        old = _old_stage(f)
        pick = [x for x in f.films if x.tconst not in old and (only is None or x.tconst in only)]
        return [_film(cat, x.tconst, x.rating) for x in pick[:k]]

    pieces: list[dict] = []
    if "E3.favorites" in by_id:
        pieces.append({"id": "E3.favorites", "tipo": "favoritas de la etapa actual", "peliculas": films(by_id["E3.favorites"], 8)})
    for f in evidence.facts:
        v = f.values
        if f.id.startswith("E5.choice.c") and "terms_toward" in v:
            pieces.append({"id": f.id, "tipo": "rasgo de lo que elige ver", "tags": v["terms_toward"][:8], "peliculas": films(f)})
        elif f.id.startswith("E5.taste.c") and "tags_positive" in v:
            pieces.append({"id": f.id, "tipo": "rasgo de gusto (puntúa " + ("más alto" if v.get("sign") == "likes" else "más bajo") + ")",
                           "tags": v["tags_positive"][:8], "peliculas": films(f)})
        elif f.id.startswith("E11.crew.") and v.get("tier") == "firm":
            fr = v.get("top_franchise") if (v.get("top_franchise_share") or 0) >= FRANCHISE_SHARE else None
            pieces.append({"id": f.id, "tipo": "equipo de cine " + ("por encima" if v.get("direction") == "above" else "por debajo") + " de su promedio",
                           "nombre": v.get("name") or v.get("person_id"), "roles": v.get("roles"),
                           **({"franquicia": fr} if fr else {}), "peliculas": films(f, 4)})
    for f in evidence.facts:
        if f.id.startswith("E10.type.c") and f.values.get("tier", "firm") == "firm":
            lab = f.values.get("label_mismatch")
            pieces.append({"id": f.id, "tipo": "lo que suma a su watchlist más que antes", **({} if lab else {"tags": (f.values.get("terms_toward") or [])[:8]}),
                           "peliculas": films(f)})
    if "E9.words" in by_id:
        pieces.append({"id": "E9.words", "tipo": "palabras de sus reseñas", "palabras": _vocab(evidence)[:12]})
    if "E8.bursts" in by_id:
        bf = by_id["E8.bursts"]
        for b in _stage_bursts(bf.values)[:3]:
            pieces.append({"id": "E8.bursts", "tipo": "maratón de la etapa actual", "nombre": b["name"], "cantidad": b["count"],
                           "peliculas": films(bf, 4, b.get("tconsts") or [])})
    rw = by_id.get("E8.rewatches")
    if rw and rw.values.get("count_current_stage"):
        pieces.append({"id": "E8.rewatches", "tipo": "relecturas de la etapa actual", "cantidad": rw.values["count_current_stage"], "peliculas": films(rw, 4)})
    return {"piezas": pieces}


def archetype_prompt(inp: dict) -> str:
    return (
        "Sos un analista de cine. Recibís lo que más define a un espectador, con evidencia firme: sus películas favoritas, rasgos de lo "
        "que elige ver y de lo que le gusta (tags con sus películas), el equipo de cine con el que mejor puntúa, las palabras de sus "
        "reseñas y sus maratones. Cada pieza trae un id. Definí qué clase de espectador es: un nombre libre y breve (hasta 80 "
        "caracteres) y 2 o 3 oraciones (hasta 400 caracteres) que lo justifiquen con sus películas, en castellano rioplatense, "
        "hablándole de vos y apoyada solo en estas piezas. Citá los ids y los tconst en que te apoyás solo en los campos evidence_ids y films; el nombre y las oraciones no llevan ids ni tconst. Además, para cada pieza de rasgo "
        "(ids E5.*) devolvé un nombre legible de pocas palabras a partir de sus tags y sus películas. Respondé un JSON: "
        "{name, description, evidence_ids, films, component_names: [{id, name}]}.\n\nPiezas:\n" + json.dumps(inp, ensure_ascii=False))


_ID_IN_TEXT = re.compile(r"tt\d{7,}|\bE\d+\.")  # ids go in evidence_ids/films, never in the prose
_TT, _EID = re.compile(r"tt\d{7,}"), re.compile(r"\bE\d+\.[\w.]*\w\s*[:,;]?\s*")


def _sanitize(text: str, titles: dict[str, str]) -> str:
    """Deterministic cleanup before validating: input tconsts become titles, evidence ids and empty parentheses disappear.
    A tconst that is not in the input stays, so the validation rejects the archetype."""
    for tt, title in titles.items():
        text = re.sub(re.escape(title) + r"\s*\(\s*" + tt + r"\s*\)", title, text)  # "Title (tt…)" -> "Title"
        text = text.replace(tt, title)
    text = _EID.sub("", text)
    text = re.sub(r"\(\s*\)", "", text)
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", text)).strip()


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


_META = {"E3.favorites", "E3.rejections", "E9.words", "E7.above_consensus", "E7.below_consensus", "E5.taste.summary"}  # not content: kept out of the summary


def _summary(p: ViewerPortrait, past: bool = False) -> str:
    """Second person, strongest first, tentative items only as a separate "to confirm" tail, never asserted."""
    even = any(i.evidence_ids == ["E5.taste.summary"] for i in p.facets)
    firm = lambda xs: list(dict.fromkeys(i.name for i in _order(xs) if not i.tentative and i.evidence_ids[0] not in _META))[:4]  # noqa: E731
    parts = [(lab, firm(items)) for lab, items in (
        ("Te gustaba" if past else "Te gusta", p.facets), ("Puntuabas más bajo" if past else "Puntuás más bajo", p.repels),
        ("Elegías ver" if past else "Elegís ver", p.choices),
        ("Te movés hacia", p.drift.toward), ("Te alejás de", p.drift.away))]
    out = [f"{lab}: {'; '.join(n)}." for lab, n in parts if n]
    if even:
        out.insert(0, "Dentro de lo que elegías ver, te gustaba parejo." if past else "Dentro de lo que elegís ver, te gusta parejo.")
    if p.archetype:
        out.insert(0, f"{p.archetype.name}.")
    names = list(dict.fromkeys(i.name for sec in (p.facets, p.repels) for i in sec if i.tentative))
    head = " ".join(out)
    tail = lambda k: f"A confirmar: {'; '.join(names[:k])}{f' …y {len(names) - k} más' if k < len(names) else ''}."  # noqa: E731
    if names:
        k = next((k for k in range(len(names), -1, -1) if len(head) + 1 + len(tail(k)) <= 800), 0)
        head = _cut(head, 800 - len(tail(k)) - 1) if len(head) + 1 + len(tail(k)) > 800 else head
        return f"{head} {tail(k)}".strip()
    return _cut(head, 800)



def drop_rejected(viewer: ViewerContext) -> ViewerContext:
    """Remove the evidence ids the user rejected, and every portrait item (and the summary) that cites one. Idempotent."""
    no = set(viewer.rejected)
    if not no:
        return viewer
    ev = viewer.evidence.model_copy(update={"facts": [f for f in viewer.evidence.facts if f.id not in no]})
    p = viewer.portrait
    if p is not None:
        keep = lambda xs: [i for i in xs if not no & set(i.evidence_ids)]  # noqa: E731
        arch = p.archetype if p.archetype and not no & set(p.archetype.evidence_ids) else None
        q = p.model_copy(update={
            "facets": keep(p.facets), "repels": keep(p.repels), "choices": keep(p.choices), "blind_spots": keep(p.blind_spots),
            "drift": PortraitDrift(toward=keep(p.drift.toward), away=keep(p.drift.away)), "archetype": arch,
            "source": p.source if arch else "template",
            "vocabulary": [] if "E9.words" in no else p.vocabulary})
        p = q.model_copy(update={"summary": _summary(q)})
    return viewer.model_copy(update={"evidence": ev, "portrait": p})


def _rename(p: ViewerPortrait, names: dict[str, str]) -> ViewerPortrait:
    fix = lambda xs: [i.model_copy(update={"name": names[i.evidence_ids[0]]}) if i.evidence_ids[0] in names else i for i in xs]  # noqa: E731
    q = p.model_copy(update={"facets": fix(p.facets), "repels": fix(p.repels), "choices": fix(p.choices)})
    return q.model_copy(update={"summary": _summary(q)})


def validate_archetype(raw: Any, evidence: ViewerEvidence, cat: Catalog, tmpl: ViewerPortrait | None = None) -> tuple[ViewerPortrait, list[dict]]:
    """Template + archetype/component names if the LLM answer holds against the input; else the template, untouched."""
    tmpl = tmpl or template_portrait(evidence, cat)
    inp = archetype_input(evidence, cat)
    ids = {p["id"] for p in inp["piezas"]}
    tconsts = {f["tconst"] for p in inp["piezas"] for f in p.get("peliculas", [])}
    own = _norm(" | ".join(_strings(inp, ("title", "nombre", "franquicia"))))
    package = {t for f in compact_evidence(evidence, cat)["facts"] for t in _strings(f, ("title",))}

    def foreign(text: str) -> str | None:
        t = _norm(text)
        return next((x for x in sorted(package) if len(_norm(x).strip()) >= 4 and _norm(x) in t and _norm(x) not in own), None)

    def fail(reason, detail=None):
        return tmpl, [{"reason": reason, **({"detail": detail} if detail else {})}]

    if not isinstance(raw, dict):
        return fail("respuesta_invalida")
    name, desc = raw.get("name"), raw.get("description")
    if not (isinstance(name, str) and isinstance(desc, str) and name.strip() and desc.strip()):
        return fail("arquetipo_invalido")
    titles = {f["tconst"]: f["title"] for p in inp["piezas"] for f in p.get("peliculas", []) if f.get("title")}
    name, desc = _sanitize(name, titles), _sanitize(desc, titles)
    cited = [i for i in raw.get("evidence_ids") or [] if isinstance(i, str)]
    films = [t for t in dict.fromkeys(raw.get("films") or []) if isinstance(t, str)]
    if not cited:
        return fail("sin_evidencia")
    if (m := _ID_IN_TEXT.search(name + " " + desc)):
        return fail("id_en_texto", m.group())
    if (bad := next((i for i in cited if i not in ids), None)) is not None:
        return fail("id_inexistente", bad)
    if (bad := next((t for t in films if t not in tconsts), None)) is not None:
        return fail("pelicula_fuera_del_input", bad)
    if (bad := foreign(name + " " + desc)) is not None:
        return fail("titulo_ajeno", bad)
    comp = raw.get("component_names") or []
    comp = {x.get("id"): x.get("name") for x in comp if isinstance(x, dict)} if isinstance(comp, list) else comp if isinstance(comp, dict) else {}
    discards, names = [], {}
    for cid, nm in comp.items():
        if cid in ids and str(cid).startswith("E5.") and isinstance(nm, str) and nm.strip() and foreign(nm) is None:
            names[cid] = _cut(nm, 80)
        else:
            discards.append({"reason": "nombre_de_componente_invalido", "detail": str(cid)})
    item = PortraitItem(name=_cut(name, 80), description=_cut(desc, 400), evidence_ids=list(dict.fromkeys(cited))[:10], films=films[:10])
    return _rename(tmpl.model_copy(update={"archetype": item, "source": "llm"}), names), discards


def build_portrait(evidence: ViewerEvidence, cat: Catalog, *,
                   generate: Callable[[str], dict] | None = None) -> ViewerPortrait:
    """`generate(prompt) -> dict` is injected by the caller (no network here); any failure leaves the template as is."""
    tmpl = template_portrait(evidence, cat)
    if generate is None:
        return tmpl
    try:
        prompt = archetype_prompt(archetype_input(evidence, cat))
    except Exception:
        log.exception("archetype_input failed; portrait without archetype")
        return tmpl
    try:
        raw = generate(prompt)
    except Exception:
        log.warning("generate failed; portrait without archetype", exc_info=True)
        return tmpl
    try:
        return validate_archetype(raw, evidence, cat, tmpl)[0]
    except Exception:
        log.exception("validate_archetype failed; portrait without archetype")
        return tmpl
