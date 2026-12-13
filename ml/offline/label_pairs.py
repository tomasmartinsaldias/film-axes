"""Local web page to answer the comparison pairs; every click is saved to gold_pairs_210.csv.

    python -m ml.offline.label_pairs            # http://127.0.0.1:8765
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import polars as pl

from contracts.schemas import AXES
from ml.offline import build_gold_sample as build

# a / b: that film has more of the trait; "=": similar or cannot decide;
# na / nb / n: did not see film A, film B or either. Only a and b count in the metric.
ANSWERS = {"", "a", "b", "=", "na", "nb", "n"}
QUESTIONS = {  # rubric, "Preguntas"
    "artifice": "¿En cuál se nota más el estilo del director, la cámara o el montaje (en vez de parecer filmada como la vida real)?",
    "myth": "¿Cuál se siente más como una fábula sobre el destino, la culpa o lo simbólico (en vez de mostrar sin ilusiones cómo funcionan el dinero, el poder y la sociedad)?",
    "traction": "¿En cuál importa más «qué va a pasar después» o resolver un problema o enigma (en vez de dejarse llevar por el clima y las escenas)?",
    "opacity": "¿Cuál deja más cosas abiertas a interpretación o sin explicar (en vez de dejar bien claros su mensaje y sus reglas)?",
    "catharsis": "¿Cuál busca emocionarte más directamente con los personajes (en vez de observarlos con distancia fría o analítica)?",
    "ludic": "¿Cuál tiene más humor, ironía o absurdo (en vez de ser completamente seria de principio a fin)?",
    "epic": "¿Cuál tiene una escala más grande y espectacular (muchos lugares, multitudes, años o eras) en vez de quedarse con pocas personas en espacios chicos?",
}

PAGE = """<!doctype html><meta charset="utf-8"><title>Pares</title>
<style>
body{font-family:system-ui,sans-serif;background:#16161a;color:#eee;margin:0;padding:16px;text-align:center}
h2{font-weight:500;max-width:760px;margin:12px auto;font-size:19px;line-height:1.4}
#films{display:flex;gap:24px;justify-content:center;align-items:flex-start}
.film{width:250px;cursor:pointer;border:2px solid #333;border-radius:10px;padding:10px}
.film:hover,.sel{border-color:#e8b339}
.film img{width:100%;height:345px;object-fit:cover;border-radius:6px;background:#222}
.film b{display:block;margin-top:8px}.film small{color:#999}
button,select{background:#26262c;color:#eee;border:1px solid #444;border-radius:6px;padding:8px 14px;margin:4px;cursor:pointer}
button.sel{background:#4a3a10}
#meta{color:#999;font-size:13px}
</style>
<div id="meta"></div><h2 id="q"></h2><div id="films"></div>
<div>
<button data-v="na">No vi A (1)</button><button data-v="=">Parecidas / no puedo decidir (↓)</button><button data-v="nb">No vi B (2)</button>
<button data-v="n">No vi ninguna (0)</button>
</div>
<div><button id="prev">← Anterior (Retroceso)</button><button id="next">Siguiente sin responder (Enter)</button>
<select id="person"><option value="1">Persona 1 (210 pares)</option><option value="2">Persona 2 (35 pares)</option></select></div>
<p id="meta2" style="color:#999;font-size:13px">Elegí con clic o con ← y →</p>
<script>
let all=[],list=[],i=0,who="1";
const $=id=>document.getElementById(id), col=()=>"answer_"+who;
function filter(){list=all.filter(p=>who==="1"||p.double);i=Math.max(0,list.findIndex(p=>!p[col()]));show()}
function card(p,s){const f=p[s],d=document.createElement("div");d.className="film"+(p[col()]===s?" sel":"");
 const img=document.createElement("img");if(f.poster)img.src="https://image.tmdb.org/t/p/w342"+f.poster;
 const b=document.createElement("b");b.textContent=s.toUpperCase()+". "+f.title+" ("+f.year+")";
 const m=document.createElement("small");m.textContent=(f.original!==f.title?f.original+" · ":"")+f.director;
 d.append(img,b,m);d.onclick=()=>answer(s);return d}
function show(){const p=list[i],done=list.filter(x=>x[col()]).length;
 $("meta").textContent=p.axis+" · "+(i+1)+" de "+list.length+" · respondidos "+done;
 $("q").textContent=p.question;$("films").replaceChildren(card(p,"a"),card(p,"b"));
 document.querySelectorAll("[data-v]").forEach(b=>b.classList.toggle("sel",p[col()]===b.dataset.v))}
async function answer(v){const p=list[i];
 const r=await fetch("answer",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({pair_id:p.pair_id,person:who,value:v})});
 if(!r.ok){alert("No se guardó: "+await r.text());return}
 p[col()]=v;if(i<list.length-1)i++;show()}
document.querySelectorAll("[data-v]").forEach(b=>b.onclick=()=>{answer(b.dataset.v);b.blur()});
$("prev").onclick=e=>{i=Math.max(0,i-1);show();e.target.blur()};
$("next").onclick=e=>{const n=list.findIndex((p,k)=>k>i&&!p[col()]);i=n<0?Math.max(0,list.findIndex(p=>!p[col()])):n;show();e.target.blur()};
$("person").onchange=e=>{who=e.target.value;filter();e.target.blur()};
document.onkeydown=e=>{const k={ArrowLeft:"a",ArrowRight:"b",ArrowDown:"=","1":"na","2":"nb","0":"n"}[e.key];
 if(e.repeat)return;if(k){e.preventDefault();answer(k)}else if(e.key==="Backspace"){e.preventDefault();$("prev").click()}else if(e.key==="Enter"){$("next").click()}};
fetch("pairs").then(r=>r.json()).then(d=>{all=d;filter()});
</script>"""


def read_pairs(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=0).with_columns(
        pl.col("answer_1").fill_null(""), pl.col("answer_2").fill_null("")
    )


def save_answer(path: Path, pair_id: str, person: str, value: str) -> None:
    if person not in ("1", "2") or value not in ANSWERS:
        raise ValueError("invalid answer")
    pairs = read_pairs(path)
    if pair_id not in pairs["pair_id"]:
        raise ValueError("unknown pair")
    column = f"answer_{person}"
    pairs = pairs.with_columns(
        pl.when(pl.col("pair_id") == pair_id).then(pl.lit(value)).otherwise(pl.col(column)).alias(column)
    )
    temp = path.with_suffix(".tmp")
    pairs.write_csv(temp)
    os.replace(temp, path)


def film_cards(tconsts: list[str]) -> dict[str, dict]:
    films = build.load_films()
    build.add_languages(films, tconsts)  # also fills the TMDB cache with posters
    cards = {}
    for t in tconsts:
        data = json.loads((build.CACHE / f"{t}.json").read_text(encoding="utf-8"))
        cards[t] = {"title": films[t]["title"], "original": films[t]["original_title"], "year": films[t]["year"],
                    "director": ", ".join(films[t]["director_names"]), "poster": data.get("poster_path")}
    return cards


def make_handler(path: Path, cards: dict):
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
            if self.path != "/pairs":
                return self.reply(404, "not found")
            # "kind" (clear / even) is left out so it cannot bias the answer.
            rows = [
                {"pair_id": r["pair_id"], "axis": r["axis"], "double": r["double"] == "true",
                 "question": QUESTIONS[r["axis"]], "a": cards[r["tconst_a"]], "b": cards[r["tconst_b"]],
                 "answer_1": r["answer_1"], "answer_2": r["answer_2"]}
                for r in read_pairs(path).iter_rows(named=True)
            ]
            rows.sort(key=lambda r: (AXES.index(r["axis"]), r["pair_id"]))
            self.reply(200, json.dumps(rows), "application/json")

        def do_POST(self) -> None:
            # Requiring JSON keeps other web pages from writing answers through the browser.
            if self.path != "/answer" or self.headers.get("Content-Type") != "application/json":
                return self.reply(404, "not found")
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                save_answer(path, body["pair_id"], body["person"], body["value"])
            except (ValueError, KeyError, OSError) as error:
                return self.reply(400, str(error))
            self.reply(200, "ok")

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=build.CURATED / "gold_pairs_210.csv")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    pairs = read_pairs(args.file)
    cards = film_cards(sorted(set(pairs["tconst_a"]) | set(pairs["tconst_b"])))
    print(f"http://127.0.0.1:{args.port}", flush=True)
    # HTTPServer handles one request at a time, so saves never overlap.
    HTTPServer(("127.0.0.1", args.port), make_handler(args.file, cards)).serve_forever()


if __name__ == "__main__":
    main()
