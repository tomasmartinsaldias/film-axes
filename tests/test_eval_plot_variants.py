"""Offline tests for the plot-variant evaluation: vector mean, variant texts and cache reading (no network)."""

import numpy as np

from ml.eval import eval_plot_variants as pv

GEN = {"literal": "a man chases an illusion", "hyde": "A man falls for a woman.", "motifs": ["obsession", "doubles"],
       "readings": ["r1", "r2", "r3"]}


def test_mean_vectors_is_unit_and_symmetric():
    m = pv.mean_vectors(np.array([[2.0, 0.0], [0.0, 3.0]]))
    assert np.isclose(np.linalg.norm(m), 1.0)
    assert np.allclose(m, [2 ** -0.5, 2 ** -0.5])


def test_center_normalize_degenerate_returns_none():
    assert pv.center_normalize(np.array([1.0, 1.0]), np.array([1.0, 1.0])) is None


def test_variant_texts_and_vector():
    vt = pv.variant_texts(GEN)
    assert vt["A_hyde"] == [GEN["hyde"]] and vt["B_literal"] == [GEN["literal"]]
    assert vt["D_literal+motivos"][1] == "obsession, doubles"
    assert len(vt["E_multihyde"]) == 4
    embed = lambda ts: np.array([[len(t), 1.0] for t in ts], dtype=np.float32)  # noqa: E731
    v = pv.variant_vector(vt["C_literal+hyde"], embed, np.zeros(2, dtype=np.float32))
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_cache_roundtrip(tmp_path):
    path = tmp_path / "c.json"
    assert pv.load_cache(path) == {}
    pv.save_cache({"q1": {"text_es": "x", **GEN}}, path)
    assert pv.load_cache(path)["q1"]["motifs"] == ["obsession", "doubles"]


def test_patch_injects_only_plot_channel_and_never_encodes():
    plot_mean, tone_mean = np.zeros(2), np.zeros(2)
    calls = []
    patch = pv.PlotVectorPatch(lambda t, m: calls.append(t) or "ORIG", plot_mean)
    assert patch("x", plot_mean) == "ORIG"  # inactive: passes through
    patch.active, patch.vec = True, np.array([1.0, 0.0])
    assert np.allclose(patch(" any text ", plot_mean), [1.0, 0.0])
    assert patch("tone", tone_mean) == "ORIG"  # other channel untouched
    patch.vec = None  # channel off: must not fall back to encoding
    assert patch("x", plot_mean) is None
    assert calls == ["x", "tone"]
