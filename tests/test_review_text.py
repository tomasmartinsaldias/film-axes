import json

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from contracts.schemas import AXES, HistoryItem
from ml.engine import letterboxd_parser, text_encoder_onnx
from ml.engine.catalog import load_catalog
from ml.engine.letterboxd_parser import user_from_history
from tests.test_letterboxd_zip import cat, history  # noqa: F401 (fixture)


class FakeSession:
    """Embeds a chunk as one-hot of its first real token."""

    def __init__(self):
        self.lengths = []

    def run(self, _, feed):
        ids, mask = feed["input_ids"], feed["attention_mask"]
        self.lengths += mask.sum(1).tolist()
        out = np.zeros((len(ids), 384), dtype=np.float32)
        out[np.arange(len(ids)), ids[:, 1]] = 2.0
        return [out]


@pytest.fixture
def encoder(tmp_path, monkeypatch):
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "good": 4, "bad": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    session = FakeSession()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(text_encoder_onnx, "_load", lambda data_dir: (session, tokenizer))
    axes = {axis: {"coef": [0.0] * 384, "intercept": 0.1} for axis in AXES}
    axes[AXES[0]]["coef"][4], axes[AXES[0]]["coef"][5] = 0.5, -0.5  # "good" pushes the first axis up, "bad" down
    calibrator = {"version": "2.0.0", "method": "ridge", "clip": [-1, 1], "axes": axes}
    (tmp_path / "minilm_calibrator.json").write_text(json.dumps(calibrator), encoding="utf-8")
    text_encoder_onnx._load_projection.cache_clear()
    return session


def test_long_texts_are_split_and_averaged(encoder):
    long = " ".join(["good"] * 126 + ["bad"] * 126)
    vectors = text_encoder_onnx.encode_texts([long, "bad", ""])
    assert vectors.shape == (3, 384) and vectors.dtype == np.float32
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1, 1])
    assert vectors[0, 4] == pytest.approx(vectors[0, 5])  # two chunks of the same weight
    assert vectors[1, 5] == 1
    assert max(encoder.lengths) == text_encoder_onnx.MAX_TOKENS
    assert text_encoder_onnx.encode_texts([]).shape == (0, 384)


def test_long_reviews_are_cut(encoder):
    long = " ".join(["good"] * 126 * text_encoder_onnx.REVIEW_CHUNKS + ["bad"] * 500)
    assert text_encoder_onnx.project_reviews([long])[0, 0] == pytest.approx(0.6)  # nothing of "bad" is read
    assert len(encoder.lengths) == text_encoder_onnx.REVIEW_CHUNKS


def test_projection_is_calibrated_and_clipped(encoder):
    p = text_encoder_onnx.project_reviews(["good", "bad"])
    assert p.shape == (2, 7)
    assert p[:, 0] == pytest.approx([0.6, -0.4])
    assert p[:, 1:] == pytest.approx(0.1)


def test_missing_files_raise_an_os_error(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    with pytest.raises(OSError):
        text_encoder_onnx.encode_texts(["x"])


def reviewed(ratings, reviews: dict[int, str], hearts=()) -> list[HistoryItem]:
    items = history(ratings, hearts)
    for h in items:
        h.review = reviews.get(int(h.tconst[2:]))
    return items


RATINGS = {i: 4.5 for i in range(10)} | {i: 2.0 for i in range(20, 30)}


def fake_projection(monkeypatch, value_of: dict[str, float]):
    """Each review says `value_of[text]` on the second axis, where every film is at 0."""
    seen = []

    def project(texts):
        seen.extend(texts)
        out = np.zeros((len(texts), 7), dtype=np.float32)
        out[:, 1] = [value_of[t] for t in texts]
        return out

    monkeypatch.setattr(letterboxd_parser, "project_reviews", project)
    return seen


def test_reviews_are_fused_with_alpha_and_signed_by_the_person(cat, monkeypatch):
    base = user_from_history(history(RATINGS), [], cat).u
    fake_projection(monkeypatch, {"loved": 0.2})
    liked = user_from_history(reviewed(RATINGS, {0: "loved"}), [], cat).u
    alpha = 0.85 - 0.2 / 20
    assert liked[1] == pytest.approx(alpha * base[1] + (1 - alpha) * np.tanh(2.5 * 0.2))
    hated = user_from_history(reviewed(RATINGS, {20: "loved"}), [], cat).u  # below the person's average
    assert hated[1] == pytest.approx(alpha * base[1] - (1 - alpha) * np.tanh(2.5 * 0.2))


def test_review_without_rating_or_heart_does_not_count_for_someone_who_uses_stars(cat, monkeypatch):
    seen = fake_projection(monkeypatch, {"seen it": 1.0})
    user_from_history(reviewed(RATINGS | {15: None}, {15: "seen it"}), [], cat)
    assert seen == []
    u = user_from_history(reviewed({i: None for i in range(30)}, {15: "seen it"}, hearts=range(10)), [], cat)
    assert seen == ["seen it"] and u.u[1] < 0  # without stars, no heart means -1


def test_writing_style_is_removed_from_five_reviews_on(cat, monkeypatch):
    fake_projection(monkeypatch, {"joke": 0.8})
    base = user_from_history(history(RATINGS), [], cat).u
    four = user_from_history(reviewed(RATINGS, {i: "joke" for i in range(4)}), [], cat).u
    five = user_from_history(reviewed(RATINGS, {i: "joke" for i in range(5)}), [], cat).u
    assert four[1] > base[1] + 0.1
    assert five[1] == pytest.approx((0.85 - 0.2 * 5 / 20) * base[1])  # always the same joke says nothing


def test_without_the_encoder_the_import_is_numeric_only(cat, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "nothing"))
    base = user_from_history(history(RATINGS), [], cat)
    assert user_from_history(reviewed(RATINGS, {0: "loved"}), [], cat).u == base.u
