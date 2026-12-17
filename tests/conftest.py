import io
import zipfile

import pytest


@pytest.fixture
def make_export():
    """Build a Letterboxd export over 30 films of a catalog: 20 rated and 10 in the watchlist."""

    def build(cat) -> bytes:
        films = [(r["title_norm"], r["year"]) for r in cat.lookup.iter_rows(named=True) if r["source"] == "primary"]
        films = list(dict.fromkeys(films))[:30]
        header = "Date,Name,Year,Letterboxd URI"
        ratings = [f"2024-01-01,{title},{year},uri,{4.5 if i % 2 else 2.0}" for i, (title, year) in enumerate(films[:20])]
        watchlist = [f"2024-01-01,{title},{year},uri" for title, year in films[20:]]
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("ratings.csv", "\n".join([header + ",Rating", *ratings]))
            archive.writestr("watchlist.csv", "\n".join([header, *watchlist]))
        return buffer.getvalue()

    return build


@pytest.fixture(autouse=True)
def _no_copilot_prewarm(monkeypatch):
    """The app warms the copilot caches in a background thread at startup; tests do not need it."""
    monkeypatch.setenv("COPILOT_PREWARM", "0")
