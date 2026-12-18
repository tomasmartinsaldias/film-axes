"""D-250/D-253: E11 (crew above/below one's own average) on the real exports, by tier, with the placebo check.

Per tier: people reported on the real ratings vs. mean number reported on shuffled ratings (expected by chance).
The pre-registered criterion D-250 (8) applies to the firm tier only.

Names are resolved here only, offline, from the IMDb names file; nothing from real data is committed.
Usage: python -m ml.eval.e11_crew [--data DIR] [--exports-dir DIR] [--names FILE]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import polars as pl

from ml.engine.catalog import load_catalog
from ml.engine.film_extras import load_extras
from ml.engine.letterboxd_parser import parse_letterboxd_zip
from ml.engine.viewer_evidence.crew import TIERS, crew_facts
from ml.eval.e5_space_compare import _stage_start

N_PLACEBO = 200
MAX_PLACEBO_SHARE = 0.10
DEFAULT_NAMES = "data/raw/imdb/name.basics.tsv.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "data/artifacts"))
    ap.add_argument("--exports-dir", default="data/raw/letterboxd")
    ap.add_argument("--names", default=DEFAULT_NAMES)
    a = ap.parse_args()
    cat = load_catalog(Path(a.data))
    extras = load_extras(Path(a.data))
    title = dict(zip(cat.df["tconst"].to_list(), cat.df["title"].to_list())) if "title" in cat.df.columns else {}

    runs = []
    for z in sorted(Path(a.exports_dir).glob("*.zip")):
        user = z.stem.split("-")[1] if "-" in z.stem else z.stem
        hist, _, _ = parse_letterboxd_zip(z.read_bytes(), cat)
        runs.append((user, crew_facts(hist, cat, stage_start=_stage_start(hist, cat), extras=extras, seed=0, n_placebo=N_PLACEBO)))

    ids = {f.values["person_id"] for _, fs in runs for f in fs if f.id.startswith("E11.crew.")}
    names = {}
    if ids and Path(a.names).is_file():
        df = pl.read_csv(a.names, separator="\t", quote_char=None, null_values="\\N", infer_schema_length=0,
                         columns=["nconst", "primaryName"]).filter(pl.col("nconst").is_in(list(ids)))
        names = dict(df.iter_rows())

    shares = []
    for user, fs in runs:
        first = fs[0]
        if first.id == "E11.insufficient":
            v = first.values
            print(f"{user:<15} n={first.n} scope={v.get('scope')} INSUFFICIENT {v['reason']} gate_rho={v.get('gate_rho')} gate_p={v.get('gate_p')}")
            continue
        s = next(f for f in fs if f.id == "E11.summary").values
        print(f"{user:<15} n={s['n']} scope={s['scope']} gate_rho={s['gate_rho']:+.3f} gate_p={s['gate_p']:.3f} "
              f"candidates={s['n_candidates']} reported={s['n_reported']} firm_placebo_share={s['placebo_share']:.3f}")
        for t in TIERS:
            print(f"    {t:<9} real={s['n_by_tier'][t]:<3} by_chance={s['placebo_mean_by_tier'][t]:.2f}")
        shares.append(s["placebo_share"])
        for f in fs:
            if not f.id.startswith("E11.crew."):
                continue
            v = f.values
            who = v["name"] or names.get(v["person_id"]) or v["person_id"]
            print(f"    [{v['tier']}] {who} ({v['person_id']}) roles={','.join(v['roles'])} {v['direction']} effect={v['effect']:+.3f} "
                  f"n={v['n']} p={v['p']:.4f} q={v['q']:.4f}")
            for fm in f.films:
                print(f"        {title.get(fm.tconst, fm.tconst)}  rating={fm.rating}")
    if shares:
        pooled = sum(shares) / len(shares)
        print(f"\npooled placebo share over {len(shares)} exports that passed the gate: {pooled:.3f} "
              f"(firm, D-250 (8): <= {MAX_PLACEBO_SHARE}) -> {'OK' if pooled <= MAX_PLACEBO_SHARE else 'FAILS'}")
    else:
        print("\nno export passed the gate: placebo not measurable")


if __name__ == "__main__":
    main()
