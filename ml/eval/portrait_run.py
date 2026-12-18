"""Real run of the viewer portrait on the exports: template vs. LLM (validated), one Gemini call per export (D-255).

Local output only (reports/portrait_run/<export>.md); nothing real is committed. The prompt hash is the cache key, so a
re-run costs nothing; at most one retry per export on error. The API key is read from .env and never printed.
Usage: python -m ml.eval.portrait_run [--data DIR] [--exports-dir DIR] [--cache FILE] [--out DIR] [--env FILE] [--model M]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import httpx

from ml.engine.catalog import load_catalog
from ml.engine.film_extras import load_extras
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.review_words import load_background
from ml.engine.viewer_evidence import build_viewer_evidence
from ml.engine.viewer_portrait import archetype_input, archetype_prompt, compact_evidence, template_portrait, validate_archetype

MODEL = "gemini-3.5-flash-lite"


def _api_key(env_file: Path) -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    return key


# Structured output (D-258): the archetype and readable names for the E5 components.
_SCHEMA = {"type": "OBJECT", "required": ["name", "description", "evidence_ids", "films", "component_names"], "properties": {
    "name": {"type": "STRING"}, "description": {"type": "STRING"},
    "evidence_ids": {"type": "ARRAY", "items": {"type": "STRING"}}, "films": {"type": "ARRAY", "items": {"type": "STRING"}},
    "component_names": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["id", "name"],
                                                    "properties": {"id": {"type": "STRING"}, "name": {"type": "STRING"}}}}}}


def _call(prompt: str, key: str, model: str) -> dict:
    # Own call: backend.copilot._gemini_generate_json forces the CopilotDelta response schema and a 1024-token cap.
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 4096, "responseMimeType": "application/json",
                                 "responseSchema": _SCHEMA}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=120)
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return json.loads("".join(p.get("text", "") for p in parts))


def _item_md(i) -> str:
    films = f" · pelis: {', '.join(i.films)}" if i.films else ""
    return f"- {'**(a confirmar)** ' if i.tentative else ''}**{i.name}** (fuerza {i.strength}): {i.description}{films} · `{', '.join(i.evidence_ids)}`"


def _portrait_md(p) -> str:
    out = [f"_source: {p.source}_", "", f"**Resumen:** {p.summary}", ""]
    if p.archetype:
        out += ["### Arquetipo", _item_md(p.archetype), ""]
    for title, items in (("Facetas", p.facets), ("Repele", p.repels), ("Elige ver", p.choices),
                         ("Deriva hacia", p.drift.toward), ("Deriva desde", p.drift.away), ("Puntos ciegos", p.blind_spots)):
        out += [f"### {title} ({len(items)})", *(_item_md(i) for i in items), ""]
    return "\n".join(out + [f"**Vocabulario:** {', '.join(p.vocabulary)}", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/artifacts")
    ap.add_argument("--exports-dir", default="data/raw/letterboxd")
    ap.add_argument("--cache", default="data/cache/portrait_gemini.json")
    ap.add_argument("--out", default="reports/portrait_run")
    ap.add_argument("--env", default=".env")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    data, cache_path, out = Path(a.data), Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    cat, extras, bg = load_catalog(data), load_extras(data), load_background(data)
    key = _api_key(Path(a.env))
    for z in sorted(Path(a.exports_dir).glob("*.zip")):
        user = z.stem.split("-")[1]
        hist, wl, _ = parse_letterboxd_zip(z.read_bytes(), cat)
        ev = build_viewer_evidence(hist, wl, cat, extras=extras, review_background=bg)
        compact = compact_evidence(ev, cat)
        size = len(json.dumps(compact, ensure_ascii=False))
        inp = archetype_input(ev, cat)
        prompt = archetype_prompt(inp)
        h = hashlib.sha256((a.model + "\n" + prompt).encode("utf-8")).hexdigest()
        raw, err = cache.get(h), None
        for attempt in range(3 if raw is None else 0):  # 503/429: up to 2 retries after 2 s and 8 s
            try:
                raw = _call(prompt, key, a.model)
                cache[h] = raw
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                break
            except Exception as e:  # noqa: BLE001 - reported, never printed with the key
                err = f"{type(e).__name__}: {str(e)[:120].replace(key, '***') if key else str(e)[:120]}"
                if attempt == 2 or getattr(getattr(e, "response", None), "status_code", None) not in (429, 503):
                    break
                time.sleep((2, 8)[attempt])
        tmpl = template_portrait(ev, cat)
        md = [f"# {user}", "", f"Compacto: {size} caracteres · {len(compact['facts'])}/{len(ev.facts)} hechos · entrada del arquetipo: {len(inp['piezas'])} piezas, prompt {len(prompt)} caracteres", ""]
        discards, arch = [], None
        if raw is None:
            md += [f"**LLM sin respuesta:** {err}", ""]
        else:
            llm, discards = validate_archetype(raw, ev, cat, tmpl)
            arch = llm.archetype
            md += [f"## Retrato con arquetipo del LLM ({'válido' if arch else 'INVÁLIDO: ' + str(discards)})", "", _portrait_md(llm),
                   "### Nombres de componentes pedidos al LLM", *(f"- {c['id']}: {c['name']}" for c in raw.get("component_names", [])),
                   "### Validación", *(f"- {d}" for d in discards), ""]
        md += ["## Plantilla (sin LLM)", "", _portrait_md(tmpl)]
        (out / f"{user}.md").write_text("\n".join(md), encoding="utf-8")
        print(user, "compact", size, "prompt", len(prompt), "arquetipo:", arch.name if arch else None, "| nombres:",
              {c["id"]: c["name"] for c in (raw or {}).get("component_names", [])}, "| fallos:", discards, "err", err, flush=True)


if __name__ == "__main__":
    main()
