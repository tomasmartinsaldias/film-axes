"""Check the invariants of catalog_7axes before publishing it (contracts.md §4.1). Exit code 1 if any fails.

Usage: python -m ml.offline.audit_geometry [data_dir]
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import AXES

MAX_CORRELATION = 0.70
MIN_RHO, MIN_RHO_MEAN = 0.65, 0.72


def failures(catalog: pl.DataFrame, report: dict) -> list[str]:
    values = catalog.select([f"ax_{a}" for a in AXES]).to_numpy()
    out = []
    if np.isnan(values).any():
        return ["axes have nulls"]
    if np.abs(values).max() > 1:
        out.append("axes out of [-1, 1]")
    constant = [a for k, a in enumerate(AXES) if values[:, k].std() == 0]
    if constant:
        return out + [f"constant axis: {', '.join(constant)}"]
    corr = np.corrcoef(values.T)
    out += [f"|r| = {abs(corr[i, j]):.2f} between {AXES[i]} and {AXES[j]}"
            for i in range(len(AXES)) for j in range(i) if abs(corr[i, j]) >= MAX_CORRELATION]
    out += [f"rho {report['per_axis'][a]['rho']:.3f} on {a} (floor {MIN_RHO})"
            for a in AXES if not report["per_axis"][a]["rho"] >= MIN_RHO]  # not >= also catches NaN
    if not report["rho_mean"] >= MIN_RHO_MEAN:
        out.append(f"mean rho {report['rho_mean']:.3f} (floor {MIN_RHO_MEAN})")
    return out


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/artifacts")
    report = json.loads((folder / "axes_report.json").read_text(encoding="utf-8"))
    found = failures(pl.read_parquet(folder / "catalog_7axes.parquet"), report)
    print("\n".join(found) if found else "all invariants hold")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
