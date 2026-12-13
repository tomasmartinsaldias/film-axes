"""Local page to review the Gold Standard labels of the films the reviewer has watched.

The first BLIND films are scored without seeing the model's values, to measure agreement without
anchoring; the rest show them, to accept or change. Answers go to data/curated/gold_audit.csv and
`--apply` writes them into gold_standard_250.csv.

    python -m ml.offline.audit_gold data/raw/letterboxd-<user>.zip
    python -m ml.offline.audit_gold --apply

With --extra it reviews the second batch (D-74): same blind-then-shown order, answers go to
data/curated/gold_extra_audit.csv and are never applied to the labels; --report compares them with the model.

    python -m ml.offline.audit_gold --extra data/raw/letterboxd-<user>.zip
    python -m ml.offline.audit_gold --extra --report

--compare reopens the answered films with both values on screen. Changes go to a separate file, so the blind
answers stay as they were.

    python -m ml.offline.audit_gold --extra --compare
"""

import argparse
import json
import os
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import polars as pl

from contracts.schemas import AXES
from ml.offline import build_gold_sample as build
from ml.offline.build_pairs import watched_films
from ml.offline.label_pairs import film_cards

BLIND = 10
VALUES = [i / 4 for i in range(-4, 5)]
GOLD = build.CURATED / "gold_standard_250.csv"
AUDIT = build.CURATED / "gold_audit.csv"
COLUMNS = [f"ax_{a}" for a in AXES]
EXTRA_GOLD = build.CURATED / "gold_extra_250_labels.csv"
EXTRA_AUDIT = build.CURATED / "gold_extra_audit.csv"
EXTRA_REVIEW = build.CURATED / "gold_extra_audit_review.csv"
GUIDE = {  # rubric: what each end means, and the question that decides
    "artifice": ("Naturalismo: la forma no se hace notar", "Artificio: puesta en escena autoconsciente", "¿Se nota la puesta en escena?"),
    "myth": ("Materialismo: intereses, poder y sistemas", "Mito: destino, símbolos, lo trascendente", "¿Se juega algo trascendente, o intereses y sistemas?"),
    "traction": ("Deriva: clima y episodios", "Tracción: causa y efecto hacia un objetivo", "¿Mueve la causalidad o el clima?"),
    "opacity": ("Claridad: la película explica su sentido", "Opacidad: sentido abierto, sin explicar", "¿La película explica su sentido?"),
    "catharsis": ("Distancia: observar con frialdad", "Catarsis: sentir con los personajes", "¿Pide sentir con alguien o examinarlo?"),
    "ludic": ("Solemnidad: seriedad sostenida", "Juego: humor, ironía, sátira", "¿Hay humor o ironía en el tono?"),
    "epic": ("Cámara: pocas personas, pocos espacios", "Épica: gran despliegue en pantalla", "¿Cuánto mundo y despliegue hay en pantalla?"),
}


def read_audit(path: Path) -> dict[str, dict]:
    return {r["tconst"]: r for r in pl.read_csv(path).to_dicts()} if path.exists() else {}


def save(path: Path, tconst: str, blind: bool, values: dict[str, float]) -> None:
    if set(values) != set(AXES) or any(v not in VALUES for v in values.values()):
        raise ValueError("every axis needs a value of the scale")
    rows = read_audit(path)
    # a film first scored blind stays blind if it is corrected later
    blind = rows.get(tconst, {}).get("blind", blind)
    rows[tconst] = {"tconst": tconst, "blind": blind, **{f"ax_{a}": float(values[a]) for a in AXES}}
    temp = path.with_suffix(".tmp")
    pl.DataFrame(list(rows.values())).write_csv(temp)
    os.replace(temp, path)


def apply(gold: pl.DataFrame, audit: dict[str, dict]) -> pl.DataFrame:
    rows = [{**r, **{c: audit[r["tconst"]][c] for c in COLUMNS}} if r["tconst"] in audit else r
            for r in gold.to_dicts()]
    return pl.DataFrame(rows, schema=gold.schema)


def agreement(labels: pl.DataFrame, audit: dict[str, dict]) -> list[tuple[str, int, int, int]]:
    """(axis, answered, within 0.25 of the model, 0.5 or more apart)."""
    model = {r["tconst"]: r for r in labels.to_dicts()}
    out = []
    for axis, column in zip(AXES, COLUMNS):
        gaps = [abs(row[column] - model[t][column]) for t, row in audit.items()]
        out.append((axis, len(gaps), sum(g <= 0.25 for g in gaps), sum(g >= 0.5 for g in gaps)))
    return out


def make_handler(films: list[dict], audit_path: Path = AUDIT):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: str, kind: str = "text/plain") -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/":
                return self.reply(200, PAGE, "text/html")
            if self.path != "/films":
                return self.reply(404, "not found")
            done = read_audit(audit_path)
            rows = []
            for f in films:
                saved = done.get(f["tconst"])
                shown = saved or (None if f["blind"] else f["model"])
                gemini = {a: f["model"][f"ax_{a}"] for a in AXES} if f.get("compare") else None
                rows.append({**{k: f[k] for k in ("tconst", "blind", "card")}, "done": bool(saved), "gemini": gemini,
                             "values": {a: shown[f"ax_{a}"] for a in AXES} if shown else {}})
            self.reply(200, json.dumps({"films": rows, "axes": [[a, *GUIDE[a]] for a in AXES]}), "application/json")

        def do_POST(self) -> None:
            # Requiring JSON keeps other web pages from writing answers through the browser.
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply(404, "not found")
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                film = next(f for f in films if f["tconst"] == body["tconst"])
                save(audit_path, film["tconst"], film["blind"], body["values"])
            except (ValueError, KeyError, StopIteration, OSError) as error:
                return self.reply(400, str(error))
            self.reply(200, "ok")

        def log_message(self, *args) -> None:
            pass

    return Handler


PAGE = """<!doctype html><meta charset="utf-8"><title>Auditoría</title>
<style>
body{font-family:system-ui;background:#141414;color:#eee;max-width:900px;margin:20px auto;padding:0 16px}
header{display:flex;gap:16px;align-items:center}img{width:110px;border-radius:6px}
.axis{margin:14px 0;border-top:1px solid #333;padding-top:8px}.q{font-size:13px;color:#aaa;margin:2px 0 6px}
.poles{display:flex;justify-content:space-between;gap:16px;font-size:12px;color:#888;max-width:560px}.poles span:last-child{text-align:right}
button{background:#242424;color:#eee;border:1px solid #444;border-radius:6px;padding:6px 10px;margin:2px;cursor:pointer}
button.sel{background:#e0a83c;color:#000;border-color:#e0a83c}
button.gem{outline:3px solid #4aa3ff;outline-offset:1px}
</style>
<div id="meta"></div><header><img id="poster"><div><h2 id="title"></h2><div id="sub"></div></div></header>
<div id="axes"></div>
<p><button id="prev">← Anterior</button> <button id="save">Guardar y seguir (Enter)</button> <button id="skip">Saltar (no la recuerdo)</button></p>
<script>
let films=[],axes=[],i=0,values={};
const $=id=>document.getElementById(id);
function show(){const f=films[i];values={...f.values};
 $("meta").textContent=(i+1)+" de "+films.length+" · guardadas "+films.filter(x=>x.done).length+
  (f.gemini?" · amarillo: el tuyo · borde azul: Gemini":
   f.blind?" · SIN ver el puntaje del modelo: puntuá vos":" · puntaje del modelo marcado: cambiá lo que no compartas");
 $("title").textContent=f.card.title+" ("+f.card.year+")";$("sub").textContent=f.card.director+(f.done?" · ya guardada":"");
 $("poster").src=f.card.poster?"https://image.tmdb.org/t/p/w342"+f.card.poster:"";
 $("axes").replaceChildren(...axes.map(([a,low,high,q])=>{const d=document.createElement("div");d.className="axis";
  d.innerHTML="<b>"+a+"</b><div class=q></div><div class=poles><span></span><span></span></div>";d.querySelector(".q").textContent=q;
  const ends=d.querySelectorAll(".poles span");ends[0].textContent="-1 · "+low;ends[1].textContent="+1 · "+high;
  for(let k=-4;k<=4;k++){const v=k/4,b=document.createElement("button");b.textContent=(v>0?"+":"")+v;
   const g=f.gemini&&f.gemini[a]===v?" gem":"";b.className=(values[a]===v?"sel":"")+g;
   b.onclick=()=>{values[a]=v;d.querySelectorAll("button").forEach(x=>x.classList.remove("sel"));b.classList.add("sel");b.blur()};d.append(b)}
  return d}));window.scrollTo(0,0)}
async function save(){const f=films[i];
 if(Object.keys(values).length<axes.length){alert("Falta puntuar algún eje");return}
 const r=await fetch("save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({tconst:f.tconst,values})});
 if(!r.ok){alert("No se guardó: "+await r.text());return}
 f.values={...values};f.done=true;next()}
function next(){if(i<films.length-1)i++;show()}
$("save").onclick=e=>{save();e.target.blur()};$("skip").onclick=e=>{next();e.target.blur()};
$("prev").onclick=e=>{i=Math.max(0,i-1);show();e.target.blur()};
document.onkeydown=e=>{if(e.key==="Enter"&&!e.repeat){e.preventDefault();save()}};
fetch("films").then(r=>r.json()).then(d=>{films=d.films;axes=d.axes;i=Math.max(0,films.findIndex(f=>!f.done||f.gemini&&!f.seen));show()});
</script>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("export", nargs="?", help="Letterboxd export of the reviewer")
    parser.add_argument("--apply", action="store_true", help="write the audit into the gold file")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--blind", type=int, default=BLIND, help="films scored without seeing the model")
    parser.add_argument("--extra", action="store_true", help="review the second batch")
    parser.add_argument("--report", action="store_true", help="with --extra: compare the answers with the model")
    parser.add_argument("--compare", action="store_true", help="with --extra: own and model values side by side")
    args = parser.parse_args()
    if args.compare and not args.extra:
        parser.error("--compare needs --extra")
    if args.extra and args.apply:
        parser.error("the second batch is a test set: its labels are not edited")
    gold = pl.read_csv(EXTRA_GOLD if args.extra else GOLD)
    audit_path = EXTRA_AUDIT if args.extra else AUDIT
    if args.report:
        audit = read_audit(audit_path)
        for blind in (True, False):  # seeing the value anchors the answer, so they are never pooled
            part = {t: r for t, r in audit.items() if r["blind"] == blind}
            print("blind" if blind else "with the model's value shown", f"({len(part)} films)")
            for axis, n, close, far in agreement(gold, part):
                print(f"  {axis:10s} within 0.25: {close} of {n}  0.5 or more apart: {far}")
        return
    if args.apply:
        audit = read_audit(AUDIT)
        apply(gold, audit).write_csv(GOLD)
        print(f"applied {len(audit)} audited films to {GOLD.name}")
        return
    if args.compare:
        if not EXTRA_REVIEW.exists():
            pl.read_csv(EXTRA_AUDIT).with_columns(blind=pl.lit(False)).write_csv(EXTRA_REVIEW)
        mine = read_audit(EXTRA_REVIEW)
        model = {r["tconst"]: r for r in gold.to_dicts()}
        # largest disagreements first
        order = sorted(mine, key=lambda t: -sum(abs(mine[t][c] - model[t][c]) for c in COLUMNS))
        cards = film_cards(order)
        films = [{"tconst": t, "blind": False, "compare": True, "card": cards[t], "model": model[t]} for t in order]
        print(f"{len(films)} films · http://127.0.0.1:{args.port}", flush=True)
        HTTPServer(("127.0.0.1", args.port), make_handler(films, EXTRA_REVIEW)).serve_forever()
    if not args.export:
        parser.error("the export is required")
    seen = watched_films(args.export, build.load_films())
    rows = [r for r in gold.to_dicts() if r["tconst"] in seen]
    random.Random(build.SEED).shuffle(rows)
    cards = film_cards([r["tconst"] for r in rows])
    films = [{"tconst": r["tconst"], "blind": n < args.blind, "card": cards[r["tconst"]], "model": r}
             for n, r in enumerate(rows)]
    print(f"{len(films)} films · http://127.0.0.1:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), make_handler(films, audit_path)).serve_forever()


if __name__ == "__main__":
    main()
