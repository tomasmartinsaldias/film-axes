import polars as pl
import pytest

from contracts.schemas import AXES
from ml.offline.audit_gold import apply, read_audit, save


def test_save_keeps_blind_flag_and_apply_replaces_only_audited(tmp_path):
    path = tmp_path / "audit.csv"
    values = {a: 0.25 for a in AXES}
    save(path, "a", True, values)
    save(path, "a", False, {**values, "epic": -1.0})
    with pytest.raises(ValueError):
        save(path, "b", False, {**values, "epic": 0.3})
    audit = read_audit(path)
    assert audit["a"]["blind"] is True and list(audit) == ["a"]
    gold = pl.DataFrame([{"tconst": t, **{f"ax_{a}": 1.0 for a in AXES}, "notes": ""} for t in ("a", "c")])
    out = apply(gold, audit)
    assert out["ax_epic"].to_list() == [-1.0, 1.0] and out["ax_myth"].to_list() == [0.25, 1.0]
