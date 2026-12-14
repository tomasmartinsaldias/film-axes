"""Sanitize and match public profile datasets (Fameboxd & Sight and Sound 2022) to catalog_base.

Reads:
- data/artifacts/catalog_base.parquet
- data/artifacts/title_lookup.parquet
- data/raw/public_profiles/fameboxd (via 00_download_public_profiles.py)
- data/raw/public_profiles/sight-and-sound (via 00_download_public_profiles.py)

Writes:
- data/curated/public_profiles/fameboxd_people.parquet
- data/curated/public_profiles/fameboxd_entries.parquet
- data/curated/public_profiles/sight_and_sound_2022_directors.parquet
- data/curated/public_profiles/sanitization_report.json

Usage:
    python pipeline/05_sanitize_public_profiles.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.engine.copilot_session import normalize_title

ARTIFACTS_DIR = ROOT / "data" / "artifacts"
RAW_PUBLIC_DIR = ROOT / "data" / "raw" / "public_profiles"
OUT_DIR = ROOT / "data" / "curated" / "public_profiles"
_SOURCE_RANK = {"primary": 0, "original": 1, "aka": 2}
_LEADING_ARTICLES_RE = re.compile(r"^(the|a|an|el|la|los|las|le|les|l|il|lo|der|die|das)\s+")
_ELISION_SPACE_RE = re.compile(r"\b([ldonsLDONS]['’])\s+")


def norm_extra(text: str) -> str:
    """Extend normalize_title with characters that NFKD does not decompose and elision spacing."""
    if not text:
        return ""
    t = (
        text.replace("×", "x")
        .replace("ß", "ss")
        .replace("Æ", "AE").replace("æ", "ae")
        .replace("Œ", "OE").replace("œ", "oe")
        .replace("Ø", "O").replace("ø", "o")
        .replace("Ł", "L").replace("ł", "l")
        .replace("ı", "i")
        .replace("²", " 2").replace("³", " 3")
        .replace("⅓", " 1/3").replace("½", " 1/2")
    )
    t = _ELISION_SPACE_RE.sub(r"\1", t)
    return normalize_title(t)


def norm_person(name: str) -> str:
    t = unicodedata.normalize("NFKD", name or "")
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def _git_rev(repo_dir: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


class CatalogMatcher:
    """Multi-stage conservative title+year matcher with optional director verification."""

    def __init__(self, catalog_path: Path, lookup_path: Path) -> None:
        cat = pl.read_parquet(
            catalog_path,
            columns=["tconst", "title", "original_title", "year", "director_names", "num_votes"],
        )
        lookup = pl.read_parquet(lookup_path)

        self.cat_info: dict[str, dict] = {row["tconst"]: row for row in cat.iter_rows(named=True)}
        votes_map = {tc: info["num_votes"] for tc, info in self.cat_info.items()}

        self.found_exact: dict[tuple[str, int], tuple[tuple[int, int], str]] = {}
        self.found_ext: dict[tuple[str, int], tuple[tuple[int, int], str]] = {}
        self.found_nospace_prim: dict[tuple[str, int], tuple[tuple[int, int], str]] = {}
        self.all_titles_by_tc: dict[str, set[str]] = {}

        for title, year, tconst, source in lookup.select("title_norm", "year", "tconst", "source").iter_rows():
            if tconst not in votes_map:
                continue
            rank = (_SOURCE_RANK.get(source, 3), -votes_map[tconst])
            key = (title, year)
            if key not in self.found_exact or rank < self.found_exact[key][0]:
                self.found_exact[key] = (rank, tconst)
            self.all_titles_by_tc.setdefault(tconst, set()).add(title)
            if source in ("primary", "original"):
                ns = title.replace(" ", "")
                if ns and ((ns, year) not in self.found_nospace_prim or rank < self.found_nospace_prim[(ns, year)][0]):
                    self.found_nospace_prim[(ns, year)] = (rank, tconst)

        for tc, info in self.cat_info.items():
            y = int(info["year"])
            for idx, col in enumerate(("title", "original_title")):
                val = info[col]
                if not val:
                    continue
                ne = norm_extra(val)
                rank = (idx, -info["num_votes"])
                if (ne, y) not in self.found_ext or rank < self.found_ext[(ne, y)][0]:
                    self.found_ext[(ne, y)] = (rank, tc)
                self.all_titles_by_tc.setdefault(tc, set()).add(ne)
                ns = ne.replace(" ", "")
                if ns and ((ns, y) not in self.found_nospace_prim or rank < self.found_nospace_prim[(ns, y)][0]):
                    self.found_nospace_prim[(ns, y)] = (rank, tc)

        # Full director name index (exact order + token-sorted for East Asian name order; never surname-only)
        self.by_dir_full: dict[str, list[str]] = {}
        for tc, info in self.cat_info.items():
            for d in info["director_names"] or []:
                nd = norm_person(d)
                if nd:
                    self.by_dir_full.setdefault(nd, []).append(tc)
                    ts = " ".join(sorted(nd.split()))
                    if ts != nd:
                        self.by_dir_full.setdefault(ts, []).append(tc)

    @staticmethod
    def _lookup(table: dict, key_str: str, year: int, max_delta: int = 1) -> str | None:
        if not key_str:
            return None
        if (key_str, year) in table:
            return table[(key_str, year)][1]
        for d in range(1, max_delta + 1):
            near = [table[(key_str, y)] for y in (year - d, year + d) if (key_str, y) in table]
            if near:
                return min(near)[1]
        return None

    def match_title_strict(self, title: str, year_val: str | int | None) -> tuple[str | None, str]:
        if not title or year_val is None:
            return None, "invalid"
        try:
            year = int(str(year_val).strip())
        except ValueError:
            return None, "invalid"

        tn = normalize_title(title)
        tc = self._lookup(self.found_exact, tn, year, max_delta=1)
        if tc:
            return tc, "stage0_exact"

        te = norm_extra(title)
        tc = self._lookup(self.found_exact, te, year, max_delta=1) or self._lookup(self.found_ext, te, year, max_delta=1)
        if tc:
            return tc, "stage1_char"

        if "&" in title:
            ta = norm_extra(title.replace("&", " and "))
            tc = self._lookup(self.found_exact, ta, year, max_delta=1) or self._lookup(self.found_ext, ta, year, max_delta=1)
            if tc:
                return tc, "stage1_amp"

        ns = te.replace(" ", "")
        if len(ns) >= 6:
            tc = self._lookup(self.found_nospace_prim, ns, year, max_delta=0)
            if tc:
                return tc, "stage1_nospace_exactyr"

        return None, "unmatched"

    def match_with_director(self, title: str, year_val: str | int | None, director: str) -> tuple[str | None, str]:
        if not title:
            return None, "invalid"
        year = int(str(year_val).strip()) if year_val is not None and str(year_val).strip().isdigit() else None

        if year is not None:
            tc, stage = self.match_title_strict(title, year)
            if tc:
                return tc, stage

        if not director or year is None:
            return None, "unmatched"

        dir_cands: list[str] = []
        for dpart in re.split(r"[,&/]", director):
            nd = norm_person(dpart)
            if not nd:
                continue
            dir_cands.extend(self.by_dir_full.get(nd, []))
            ts = " ".join(sorted(nd.split()))
            if ts != nd:
                dir_cands.extend(self.by_dir_full.get(ts, []))
        dir_cands = list(dict.fromkeys(dir_cands))
        if not dir_cands:
            return None, "unmatched"

        te = norm_extra(title)
        for tc in dir_cands:
            if abs(self.cat_info[tc]["year"] - year) <= 4 and te in self.all_titles_by_tc.get(tc, ()):
                return tc, "stage2_dir_exact_year4"

        stripped = _LEADING_ARTICLES_RE.sub("", te).strip()
        if stripped and stripped != te:
            for tc in dir_cands:
                if abs(self.cat_info[tc]["year"] - year) <= 1:
                    if any(stripped == t or t.startswith(stripped + " ") for t in self.all_titles_by_tc.get(tc, ())):
                        return tc, "stage2_dir_article"

        if len(te) >= 6:
            for tc in dir_cands:
                if abs(self.cat_info[tc]["year"] - year) <= 2:
                    if any(len(t) >= 5 and (te.startswith(t) or t.startswith(te)) for t in self.all_titles_by_tc.get(tc, ())):
                        return tc, "stage2_dir_subtitle"

        same_yr = [tc for tc in dir_cands if abs(self.cat_info[tc]["year"] - year) <= 1]
        if same_yr:
            scored = []
            for tc in same_yr:
                best = max(
                    (SequenceMatcher(None, te, t).ratio() for t in self.all_titles_by_tc.get(tc, ())),
                    default=0.0,
                )
                scored.append((best, self.cat_info[tc]["num_votes"], tc))
            scored.sort(reverse=True)
            if scored[0][0] >= 0.65:
                return scored[0][2], "stage2_dir_fuzzy_aka"

        return None, "unmatched"


def load_ss_voter_names(ss_dir: Path) -> set[str]:
    """Return normalized names of all voters (directors and critics) in Sight & Sound 2022."""
    names: set[str] = set()
    # Raw S&S 2022 CSVs have no header row.
    with open(ss_dir / "2022" / "csv_raw_data" / "voters_2022.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                nn = norm_person(row[1])
                if nn:
                    names.add(nn)
    return names


def process_fameboxd(
    matcher: CatalogMatcher,
    fameboxd_dir: Path,
    ss_voter_names: set[str],
    out_dir: Path = OUT_DIR,
) -> dict:
    data_dir = fameboxd_dir / "src" / "data"
    with open(data_dir / "films.json", encoding="utf-8") as f:
        films = json.load(f)
    with open(data_dir / "people.json", encoding="utf-8") as f:
        people_meta = {p["username"]: p for p in json.load(f)}

    slug_match: dict[str, tuple[str | None, str]] = {}
    film_stages = Counter()
    recovered_films = []
    for slug, info in films.items():
        title, year = info[0], info[1] if len(info) > 1 else None
        tc, st = matcher.match_title_strict(title, year)
        slug_match[slug] = (tc, st)
        film_stages[st] += 1
        if st not in ("stage0_exact", "unmatched", "invalid") and tc is not None:
            recovered_films.append({
                "stage": st,
                "raw_title": title,
                "raw_year": year,
                "tconst": tc,
                "catalog_title": matcher.cat_info[tc]["title"],
                "catalog_year": matcher.cat_info[tc]["year"],
            })

    people_rows = []
    entry_rows = []
    excluded_ss_overlap = []
    total_entries = 0
    total_rated = 0

    for pfile in sorted(glob.glob(str(data_dir / "people" / "*.json"))):
        username = Path(pfile).stem
        meta = people_meta.get(username, {})
        display_name = meta.get("name", username)
        if norm_person(display_name) in ss_voter_names:
            excluded_ss_overlap.append({"username": username, "name": display_name})
            continue

        with open(pfile, encoding="utf-8") as f:
            entries = json.load(f).get("entries", [])

        seen_tconst: dict[str, dict] = {}
        matched_cnt = 0
        rated_cnt = 0
        matched_rated_cnt = 0

        for e in entries:
            total_entries += 1
            r = e.get("r")
            if r is not None:
                total_rated += 1
                rated_cnt += 1
            tc, st = slug_match.get(e.get("s", ""), (None, "unmatched"))
            if tc is None:
                continue
            matched_cnt += 1
            if r is not None:
                matched_rated_cnt += 1

            d_str = e.get("d") or ""
            prev = seen_tconst.get(tc)
            # Keep the most recent rated entry (or most recent entry if unrated)
            cand_key = (r is not None, d_str)
            prev_key = (prev["rating"] is not None, prev["date"] or "") if prev else None
            if prev is None or cand_key > prev_key:
                seen_tconst[tc] = {
                    "username": username,
                    "tconst": tc,
                    "rating": float(r) if r is not None else None,
                    "date": e.get("d"),
                    "match_stage": st,
                }

        entry_rows.extend(seen_tconst.values())
        people_rows.append({
            "username": username,
            "name": display_name,
            "description": meta.get("description", ""),
            "tags": [str(t) for t in (meta.get("tags") or [])],
            "followers": int(meta.get("followers") or 0),
            "total_entries": len(entries),
            "matched_entries": matched_cnt,
            "unique_matched_films": len(seen_tconst),
            "rated_entries": rated_cnt,
            "matched_rated_entries": matched_rated_cnt,
        })

    pl.DataFrame(
        people_rows,
        schema={
            "username": pl.Utf8,
            "name": pl.Utf8,
            "description": pl.Utf8,
            "tags": pl.List(pl.Utf8),
            "followers": pl.Int64,
            "total_entries": pl.Int32,
            "matched_entries": pl.Int32,
            "unique_matched_films": pl.Int32,
            "rated_entries": pl.Int32,
            "matched_rated_entries": pl.Int32,
        },
    ).write_parquet(out_dir / "fameboxd_people.parquet")

    pl.DataFrame(
        entry_rows,
        schema={
            "username": pl.Utf8,
            "tconst": pl.Utf8,
            "rating": pl.Float32,
            "date": pl.Utf8,
            "match_stage": pl.Utf8,
        },
    ).write_parquet(out_dir / "fameboxd_entries.parquet")

    return {
        "source_commit": _git_rev(fameboxd_dir),
        "unique_films_total": len(films),
        "unique_film_stages": dict(film_stages),
        "people_kept": len(people_rows),
        "excluded_ss_overlap_count": len(excluded_ss_overlap),
        "excluded_ss_overlap": excluded_ss_overlap,
        "total_entries_kept_people": total_entries,
        "matched_entries": sum(p["matched_entries"] for p in people_rows),
        "dedup_entries_written": len(entry_rows),
        "total_rated_entries": total_rated,
        "matched_rated_entries": sum(p["matched_rated_entries"] for p in people_rows),
        "recovered_unique_films": recovered_films,
    }


def process_sight_and_sound(matcher: CatalogMatcher, ss_dir: Path, out_dir: Path = OUT_DIR) -> dict:
    raw_dir = ss_dir / "2022" / "csv_raw_data"
    voters: dict[str, dict] = {}
    # Raw S&S 2022 CSVs have no header row.
    with open(raw_dir / "voters_2022.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 5:
                voters[row[0]] = {"name": row[1], "role": row[3], "country": row[4]}

    vote_stages = Counter()
    seen_votes: set[tuple[str, str]] = set()
    vote_rows = []
    recovered_map: dict[tuple[str, str, str], dict] = {}
    total_dir_votes = 0

    with open(raw_dir / "votes_2022.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 7:
                continue
            v_slug, _, _, title, _, year, director = row[:7]
            voter = voters.get(v_slug)
            if not voter or voter["role"] != "director":
                continue
            total_dir_votes += 1
            tc, st = matcher.match_with_director(title, year, director)
            vote_stages[st] += 1
            if tc is None or (v_slug, tc) in seen_votes:
                continue
            seen_votes.add((v_slug, tc))
            vote_rows.append({
                "voter_slug": v_slug,
                "director_name": voter["name"],
                "country": voter["country"],
                "tconst": tc,
                "raw_title": title,
                "raw_year": year,
                "match_stage": st,
            })
            if st != "stage0_exact":
                recovered_map[(title, year, director)] = {
                    "stage": st,
                    "raw_title": title,
                    "raw_year": year,
                    "raw_director": director,
                    "tconst": tc,
                    "catalog_title": matcher.cat_info[tc]["title"],
                    "catalog_year": matcher.cat_info[tc]["year"],
                    "catalog_directors": matcher.cat_info[tc]["director_names"],
                }

    pl.DataFrame(
        vote_rows,
        schema={
            "voter_slug": pl.Utf8,
            "director_name": pl.Utf8,
            "country": pl.Utf8,
            "tconst": pl.Utf8,
            "raw_title": pl.Utf8,
            "raw_year": pl.Utf8,
            "match_stage": pl.Utf8,
        },
    ).write_parquet(out_dir / "sight_and_sound_2022_directors.parquet")

    return {
        "source_commit": _git_rev(ss_dir),
        "directors_in_poll": sum(1 for v in voters.values() if v["role"] == "director"),
        "total_director_votes": total_dir_votes,
        "matched_director_votes": len(vote_rows),
        "vote_stages": dict(vote_stages),
        "recovered_unique_films_count": len(recovered_map),
        "recovered_unique_films": list(recovered_map.values()),
    }


def verify_outputs(matcher: CatalogMatcher, out_dir: Path = OUT_DIR) -> None:
    """Assert schema, bounds, deduplication, and size invariants on the generated Parquets."""
    valid_tconsts = set(matcher.cat_info.keys())

    fb_ppl = pl.read_parquet(out_dir / "fameboxd_people.parquet")
    fb_ent = pl.read_parquet(out_dir / "fameboxd_entries.parquet")
    ss_dir = pl.read_parquet(out_dir / "sight_and_sound_2022_directors.parquet")

    assert fb_ppl["username"].n_unique() == len(fb_ppl), "duplicate usernames in fameboxd_people"
    assert fb_ent["tconst"].null_count() == 0, "null tconst in fameboxd_entries"
    assert set(fb_ent["tconst"].unique().to_list()).issubset(valid_tconsts), "unknown tconst in fameboxd_entries"
    assert fb_ent.select(["username", "tconst"]).is_unique().all(), "duplicate (username, tconst)"
    rated = fb_ent.filter(pl.col("rating").is_not_null())["rating"]
    assert ((rated >= 0.5) & (rated <= 5.0)).all(), "rating out of [0.5, 5.0]"

    assert ss_dir["tconst"].null_count() == 0, "null tconst in sight_and_sound_2022_directors"
    assert set(ss_dir["tconst"].unique().to_list()).issubset(valid_tconsts), "unknown tconst in sight_and_sound"
    assert ss_dir.select(["voter_slug", "tconst"]).is_unique().all(), "duplicate (voter_slug, tconst)"

    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    assert total_bytes < 5 * 1024 * 1024, f"output exceeds 5 MB ({total_bytes} bytes)"
    print(f"Invariants OK: {len(fb_ppl)} Fameboxd people, {len(fb_ent)} entries, {len(ss_dir)} S&S votes ({total_bytes / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanitize and match public profile datasets to catalog_base.")
    parser.add_argument("--fameboxd-dir", type=Path, default=RAW_PUBLIC_DIR / "fameboxd")
    parser.add_argument("--ss-dir", type=Path, default=RAW_PUBLIC_DIR / "sight-and-sound")
    args = parser.parse_args()

    if not args.fameboxd_dir.exists() or not args.ss_dir.exists():
        raise FileNotFoundError(
            f"Missing raw datasets in {RAW_PUBLIC_DIR}. Run `python pipeline/00_download_public_profiles.py` first."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matcher = CatalogMatcher(ARTIFACTS_DIR / "catalog_base.parquet", ARTIFACTS_DIR / "title_lookup.parquet")
    ss_voter_names = load_ss_voter_names(args.ss_dir)

    report = {
        "fameboxd": process_fameboxd(matcher, args.fameboxd_dir, ss_voter_names),
        "sight_and_sound_2022_directors": process_sight_and_sound(matcher, args.ss_dir),
    }
    with open(OUT_DIR / "sanitization_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    verify_outputs(matcher)
    print("Saved sanitized outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
