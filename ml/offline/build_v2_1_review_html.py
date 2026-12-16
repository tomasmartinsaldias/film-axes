"""Build self-contained review.html for archetypes v2.1 (D-206/D-207)."""

from __future__ import annotations

import html
import json
from pathlib import Path

import yaml


def build_v2_1_review_html(
    packages_path: Path,
    yaml_path: Path,
    eval_report_path: Path,
    out_path: Path,
) -> Path:
    pkg_data = json.loads(packages_path.read_text(encoding="utf-8"))
    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    eval_data = json.loads(eval_report_path.read_text(encoding="utf-8")) if eval_report_path.exists() else {}

    names_map = {a["id"]: a for a in yaml_data.get("archetypes", [])}
    archetypes = pkg_data["archetypes"]
    cal = pkg_data["calibration"]
    v2_comp = pkg_data.get("v2_comparison") or {}

    rows_html = []
    for a in archetypes:
        aid = a["id"]
        meta = names_map.get(aid, {})
        name = html.escape(meta.get("name", aid))
        desc = html.escape(meta.get("description", ""))
        motifs = ", ".join(html.escape(m["tag"]) for m in a.get("motifs", [])[:6])
        films = "<br>".join(
            f"{html.escape(str(f['title']))} ({f['year']}, {html.escape(str(f.get('language', '')))})"
            for f in a.get("varied_films", [])[:3]
        )
        dec_str = f"{a.get('max_decade_delta_pp', 0):.2f} pp ({html.escape(str(a.get('max_decade_label', '')))})"
        rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(aid)}</strong><br><small>{a['share']*100:.2f}%</small></td>"
            f"<td><strong>{name}</strong><br><small>{desc}</small></td>"
            f"<td class='num'>{a.get('people_top1_count', 0)}</td>"
            f"<td class='num'>{dec_str}</td>"
            f"<td class='num'>{a.get('median_rating_year', '-')}</td>"
            f"<td class='num'>{a.get('pct_users_lt_2005', 0):.1f}%</td>"
            f"<td>{motifs}</td>"
            f"<td>{films}</td>"
            f"</tr>"
        )

    def _trans_table(title: str, trans: dict[str, dict[str, int]]) -> str:
        if not trans:
            return ""
        v21_ids = [a["id"] for a in archetypes]
        hdr = "".join(f"<th>{html.escape(i)}</th>" for i in v21_ids)
        body = []
        for old_id, row in trans.items():
            hi = " class='highlight'" if old_id in ("a6", "a8") else ""
            tot = sum(row.values())
            cells = "".join(f"<td class='num'>{row.get(nid, 0)}</td>" for nid in v21_ids)
            body.append(f"<tr{hi}><td><strong>v2 {html.escape(old_id)}</strong> (n={tot})</td>{cells}</tr>")
        return f"<h3>{html.escape(title)}</h3><table><thead><tr><th>v2 \\ v2.1</th>{hdr}</tr></thead><tbody>{''.join(body)}</tbody></table>"

    ml_trans_html = _trans_table(
        "Reasignación de usuarios MovieLens >= 2012 (n=83,703) — énfasis en v2 a6/a8",
        v2_comp.get("ml_cohort_transitions", {}),
    )
    ppl_trans_html = _trans_table(
        "Reasignación de las 111 personas reales (v2 -> v2.1)",
        v2_comp.get("people_111_transitions", {}),
    )

    ui = eval_data.get("ui_simulation", {})
    v2_ui = ui.get("v2_T_cal", {})
    v21_ui = ui.get("v2_1_T_cal", {})
    ari = eval_data.get("ari_extended_b1_b2", {})

    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Revisión Arquetipos v2.1 (B1+B2)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #1a1a1a; background: #fafafa; }}
  h1, h2, h3 {{ margin-top: 24px; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 12px 0 24px; font-size: 13px; }}
  th, td {{ border: 1px solid #ddd; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f0f2f5; font-weight: 600; }}
  td.num {{ text-align: right; white-space: nowrap; }}
  tr.highlight {{ background: #fff8e1; }}
  .kpi {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0 20px; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 10px 14px; min-width: 180px; }}
  .card b {{ display: block; font-size: 18px; margin-top: 4px; }}
</style>
</head>
<body>
<h1>Arquetipos v2.1 (B1+B2: cohorte &ge; 2012 + solo contraste, k=8)</h1>
<div class="kpi">
  <div class="card"><span>Temperatura T</span><b>{cal.get('T')} (v2: {v2_ui.get('T', 0.1186)})</b></div>
  <div class="card"><span>Acuerdo mitades (N=111)</span><b>{cal.get('top1_agreement_pct')}% (kappa {cal.get('kappa')})</b></div>
  <div class="card"><span>Cobertura 111</span><b>{cal.get('clusters_with_ge1_person')}/8 (&ge;2p: {cal.get('clusters_with_ge2_people')}/8)</b></div>
  <div class="card"><span>ARI remuestreo / Seed / Mitades</span><b>{ari.get('resample_ari_mean', '-')} / {ari.get('seed42_vs_seed7_ari', '-')} / {ari.get('split_halves_ari', '-')}</b></div>
  <div class="card"><span>UI Top-1 medio (T cal)</span><b>{v21_ui.get('top1_mean_pct', '-')}% &plusmn; {v21_ui.get('top1_std_pct', '-')}%</b></div>
  <div class="card"><span>Margen Top1-Top2 &lt; 5pp</span><b>{v21_ui.get('pct_margin_lt_5pp', '-')}%</b></div>
</div>

<h2>Tabla de arquetipos v2.1 (borradores LLM + filtro evaluativo)</h2>
<table>
  <thead>
    <tr>
      <th>ID / Share</th>
      <th>Nombre y descripción borrador</th>
      <th>Personas top-1 (N=111)</th>
      <th>Máx |&Delta; década|</th>
      <th>Año calif. mediano</th>
      <th>% &lt; 2005</th>
      <th>Top-6 motivos</th>
      <th>3 películas típicas variadas</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>

<h2>Comparación lado a lado con v2 (qué fue de a6 y a8)</h2>
{ml_trans_html}
{ppl_trans_html}
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_v2_1_review_html(
        Path("data/artifacts/probes/archetypes_v2_1/archetypes_v2_1_packages.json"),
        Path("data/curated/archetypes_v2_1.yaml"),
        Path("data/artifacts/probes/archetypes_v2_1/eval_v2_1_report.json"),
        Path("data/artifacts/probes/archetypes_v2_1/review.html"),
    )
    print(f"Wrote {p}")
