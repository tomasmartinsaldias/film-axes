"""Distinctive words and citable fragments from a user's written reviews (no LLM, no embeddings)."""

import calendar
import dataclasses
import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from contracts.schemas import HistoryItem, ReviewQuote, ReviewVoice

LOVED_STARS = 4.5
MIN_TARGET_REVIEWS = 5
MIN_OTHER_REVIEWS = 10
RECENT_MONTHS = 36
MIN_RECENT_TARGET_REVIEWS = 15

STOP_ES = frozenset(
    """
    de la que el en y a los se del las un por con no una su para es al lo como mas pero
    sus le ya o este si porque esta entre cuando muy sin sobre tambien me hasta hay donde
    quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos e esto
    mi antes algunos que unos yo otro otras otra tanto esa estos mucho quienes nada muchos
    cual poco ella estar estas algunas algo nosotros mis tu te ti tus ellas nosotras
    vosotros os mio mia tuyo tuya suyo suya nuestro nuestra esos esas estoy estas esta
    estamos estan fue ser son era eran soy hace hacer pelicula peliculas asi bien cada
    vez tan toda despues ahora aun siempre puede pueden mejor ver visto vi tiene tienen
    dos va vez parte gran grande mismo misma bastante cosa cosas forma manera
    """.split()
)

STOP_EN = frozenset(
    """
    film the of and to is in it that this movie i was for but with as on his he be not
    are at an by its so all have one like has they you who just what about from her she
    or if more out there when even me my much no very really good great would can than
    been too also only will some
    """.split()
)

STOP_NOISE = frozenset("blockquote youtu youtube https www href strong spoiler letterboxd".split())


def _load_static_stopwords() -> frozenset[str]:
    path = Path(__file__).with_name("stopwords_es_en.txt")
    words = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return frozenset(words)


STOPWORDS = STOP_ES | STOP_EN | STOP_NOISE | _load_static_stopwords()

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+|(?:youtu\.be|youtube\.com)/\S+", re.IGNORECASE)
_ANY_WORD_RE = re.compile(r"[a-zñ]+")
_TOKEN_RE = re.compile(r"[a-zñ]{4,}")
_DISPLAY_WORD_RE = re.compile(r"[A-Za-zÀ-ÿñÑ]+")


def _clean_text(text: str) -> str:
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = html.unescape(cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    return cleaned


def _normalize_preserve_enie(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.lower()).replace("n\u0303", "\x00")
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return stripped.replace("\x00", "ñ")


def tokenize(text: str) -> list[str]:
    """Lowercase, strip accents (preserving ñ), remove HTML/URL noise, keep [a-zñ]{4,} outside stopwords."""
    if not text:
        return []
    norm = _normalize_preserve_enie(_clean_text(text))
    return [w for w in _TOKEN_RE.findall(norm) if w not in STOPWORDS]


def detect_language(text: str) -> Literal["es", "en"]:
    """Detect review language by stopword counts; ties default to 'es'."""
    if not text:
        return "es"
    norm = _normalize_preserve_enie(_clean_text(text))
    words = _ANY_WORD_RE.findall(norm)
    es_hits = sum(w in STOP_ES for w in words)
    en_hits = sum(w in STOP_EN for w in words)
    return "es" if es_hits >= en_hits else "en"


def log_odds(target: Counter[str], background: Counter[str], min_count: int = 3) -> dict[str, float]:
    """Log-odds z-score with informative Dirichlet prior (Monroe et al. 2008) on document frequencies."""
    nt = sum(target.values())
    nb = sum(background.values())
    if nt == 0 or nb == 0:
        return {}
    total = nt + nb
    z: dict[str, float] = {}
    for word, count_t in target.items():
        if count_t < min_count:
            continue
        count_b = background.get(word, 0)
        prior = (count_t + count_b) * 0.5
        alpha_total = total * 0.5
        denom_t = nt + alpha_total - count_t - prior
        denom_b = nb + alpha_total - count_b - prior
        if denom_t <= 0 or denom_b <= 0:
            continue
        num_t = count_t + prior
        num_b = count_b + prior
        delta = math.log(num_t / denom_t) - math.log(num_b / denom_b)
        var = 1.0 / num_t + 1.0 / num_b
        z[word] = delta / math.sqrt(var)
    return z


def reviews_fingerprint(reviews: Iterable[str | None]) -> str:
    """Stable SHA-1 fingerprint of non-empty review texts, order-independent."""
    texts = sorted(r.strip() for r in reviews if r and r.strip())
    return hashlib.sha1("\0".join(texts).encode("utf-8")).hexdigest()


@dataclass
class ReviewBackground:
    """Per-source background document frequencies by language."""

    sources: dict[str, dict] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.sources)

    def counts(self, lang: Literal["es", "en"], exclude: str | None = None) -> Counter[str]:
        """Aggregate word document frequencies for `lang`, excluding `exclude` source if present."""
        total: Counter[str] = Counter()
        for source_id, entry in self.sources.items():
            if exclude is not None and source_id == exclude:
                continue
            total.update(entry.get("lang", {}).get(lang, {}))
        return total


def _loved_mask(items: list[HistoryItem]) -> list[bool]:
    """4.5 stars or more (or the user's 80th percentile if higher), or a heart."""
    rated = sorted(h.rating for h in items if h.rating is not None)
    bar = LOVED_STARS
    if rated:
        idx = 0.8 * (len(rated) - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        q80 = rated[lo] + (rated[hi] - rated[lo]) * (idx - lo)
        bar = max(bar, q80)
    return [(h.rating is not None and h.rating >= bar) or h.liked for h in items]


def _subtract_months(d: date, months: int) -> date:
    total_months = d.year * 12 + (d.month - 1) - months
    year = total_months // 12
    month = total_months % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _recent_loved_items(items: list[HistoryItem], loved: list[bool]) -> list[HistoryItem]:
    loved_with_reviews = [
        h for h, is_loved in zip(items, loved) if is_loved and h.review and h.review.strip()
    ]
    latest = max((h.watched_date for h in items if h.watched_date is not None), default=None)
    if latest is None:
        return loved_with_reviews
    cutoff = _subtract_months(latest, RECENT_MONTHS)
    recent = [h for h in loved_with_reviews if h.watched_date is None or h.watched_date >= cutoff]
    return recent if len(recent) >= MIN_RECENT_TARGET_REVIEWS else loved_with_reviews


# Words a suffix rule would merge into a different word (lovely/love, solamente/sola).
_FOLD_KEEP = frozenset(
    "lovely friendly lonely timely homely family early only daily ugly holy belly bully jelly rally reply supply"
    " meaning wedding evening morning nothing something anything everything thing king ring string spring"
    " united wicked crooked naked sacred hundred kindred markedly"
    " solamente claramente".split()
)


def fold(word: str, lang: Literal["es", "en"]) -> str:
    """Light suffix folding so inflections of one word count once (D-157): plurals, -mente/-ly, -ing/-ed.

    Only a grouping key: the word shown is the user's most frequent form. No synonyms, no gender (casa/caso).
    """
    if word in _FOLD_KEEP:
        return word
    if lang == "en":
        if word.endswith("ies") and len(word) >= 6:
            word = word[:-3] + "y"
            return word if word in _FOLD_KEEP else fold(word, lang)
        if word.endswith("ly") and len(word) >= 6:
            word = word[:-2]
        if word.endswith("ing") and len(word) >= 7:
            return word[:-3]
        if word.endswith("ed") and len(word) >= 6:
            return word[:-2]
        if word.endswith("s") and not word.endswith("ss") and len(word) >= 5:
            return word[:-1]
        return word
    if word.endswith("mente") and len(word) >= 9:
        word = word[:-5]
    if word.endswith("es") and len(word) >= 6 and word[-3] in "lrndy":  # ciudades, mujeres; not personajes
        return word[:-2]
    if word.endswith("s") and len(word) >= 5 and word[-2] in "aeiou":
        return word[:-1]
    return word


def _folded_df_docs(docs: Iterable[Iterable[str]], lang: Literal["es", "en"]) -> Counter[str]:
    """Per-form document frequency over token lists, summed per folded key (same shape as the background)."""
    df: Counter[str] = Counter()
    for tokens in docs:
        df.update({w: 1 for w in tokens})
    folded: Counter[str] = Counter()
    for word, count in df.items():
        folded[fold(word, lang)] += count
    return folded


def _folded_df(reviews: Iterable[str], lang: Literal["es", "en"]) -> Counter[str]:
    return _folded_df_docs((tokenize(r) for r in reviews), lang)


def _word_spans(text: str) -> Iterable[tuple[str, bool, bool]]:
    """(normalized word, capitalized, sentence-initial) for every word of the cleaned text."""
    for m in _DISPLAY_WORD_RE.finditer(text):
        i = m.start() - 1
        while i >= 0 and (text[i].isspace() or text[i] in "\"“«([¿¡'‘*_-"):
            if text[i] == "\n":
                i = -1  # a line break opens a sentence
                break
            i -= 1
        initial = i < 0 or text[i] in ".!?…:"
        yield _normalize_preserve_enie(m.group(0)), m.group(0)[0].isupper(), initial


class ReviewFilter:
    """D-244 filters applied to the tokens of each review. Rules, exactly:

    (b) film text: in the review of film f, drop tokens whose folded form is in f's own text (synopsis, TMDB
        keywords, title), folded with `fold` after `tokenize`, like the counted words.
    (c) proper names: `proper_names` holds the tokens (tokenize + accent strip) of cast and director names and of
        every catalog title. A candidate token is dropped everywhere in the user's reviews iff, over all its
        occurrences in those reviews, at least half are Capitalized and NOT sentence-initial (a sentence starts at
        the text start, after . ! ? … : or a line break; opening quotes/brackets are skipped). Words used lower-case
        ("king", "black") or only at sentence start survive.
    """

    def __init__(self, lang: Literal["es", "en"], reviews: Iterable[str], film_text: Mapping[str, str] | None = None,
                 proper_names: frozenset[str] | None = None):
        self.lang = lang
        self.film_text = film_text
        self._film_forms: dict[str, frozenset[str]] = {}
        self.dropped_names: frozenset[str] = frozenset()
        if proper_names:
            total: Counter[str] = Counter()
            cap_mid: Counter[str] = Counter()
            for review in reviews:
                for word, cap, initial in _word_spans(_clean_text(review or "")):
                    if word in proper_names:
                        total[word] += 1
                        cap_mid[word] += cap and not initial
            self.dropped_names = frozenset(w for w, n in total.items() if cap_mid[w] * 2 >= n and cap_mid[w] > 0)

    def _forms(self, tconst: str) -> frozenset[str]:
        if tconst not in self._film_forms:
            text = (self.film_text or {}).get(tconst, "")
            self._film_forms[tconst] = frozenset(fold(w, self.lang) for w in tokenize(text))
        return self._film_forms[tconst]

    def tokens(self, tconst: str, review: str) -> list[str]:
        own = self._forms(tconst) if self.film_text is not None else frozenset()
        return [w for w in tokenize(review) if w not in self.dropped_names and fold(w, self.lang) not in own]


def build_film_context(cat) -> tuple[dict[str, str], frozenset[str], dict[str, str]]:
    """(film_text, proper_names, collection) from a loaded Catalog and its data_dir artifacts.

    film_text: tconst -> catalog overview + plot (film_plots) + TMDB keywords + title + original title
    + every title_lookup title (AKAs in other languages).
    proper_names: tokens of catalog director names, cast names (cast_top) and all catalog titles (candidates only,
    see ReviewFilter). collection: tconst -> TMDB collection (film_extras), only films that have one.
    """
    from ml.engine.film_extras import load_extras, load_plots

    plots = load_plots(cat.data_dir) if cat.data_dir else {}
    df = cat.df
    cols = [df[c].to_list() if c in df.columns else [None] * df.height
            for c in ("tconst", "title", "original_title", "overview", "tmdb_keywords", "director_names")]
    film_text: dict[str, str] = {}
    names: set[str] = set()
    for tconst, title, orig, overview, kws, directors in zip(*cols):
        plot = (plots.get(tconst) or {}).get("plot") or ""
        film_text[tconst] = " ".join(str(x) for x in (title, orig, overview, plot, *(kws or [])) if x)
        for text in (title, orig, *(directors or [])):
            names.update(tokenize(text or ""))
    lookup = getattr(cat, "lookup", None)  # title_lookup: every title (primary, original, aka) in any language
    if lookup is not None and lookup.height and {"tconst", "title_norm"} <= set(lookup.columns):
        akas: dict[str, list[str]] = {}
        for t, title in lookup.select("tconst", "title_norm").iter_rows():
            akas.setdefault(t, []).append(title)
        for t, titles in akas.items():
            if t in film_text:
                film_text[t] += " " + " ".join(titles)
    for cast, _ in cat.cast_by_tconst.values():
        for person in cast:
            names.update(tokenize(person))
    collection: dict[str, str] = {}
    if cat.data_dir:
        extras = load_extras(cat.data_dir)
        collection = {t: c for t, c in extras.select("tconst", "collection").iter_rows() if c}
    return film_text, frozenset(names), collection


def distinctive_words(
    items: list[HistoryItem],
    background: ReviewBackground,
    k: int = 30,
) -> list[str]:
    """Top k distinctive words of a user's recent loved reviews, excluding the author from background."""
    return [shown for shown, _ in distinctive_word_forms(items, background, k)]


def distinctive_word_forms(
    items: list[HistoryItem],
    background: ReviewBackground,
    k: int = 30,
    *,
    unit: Literal["review", "film", "franchise"] = "review",
    film_text: Mapping[str, str] | None = None,
    proper_names: frozenset[str] | None = None,
    collection: Mapping[str, str] | None = None,
) -> list[tuple[str, frozenset[str]]]:
    """Top k (shown word, every surface form folded into it) of the user's recent loved reviews.

    Default (unit="review", no film_text/proper_names) is the original behavior. D-244 opt-ins: `film_text` and
    `proper_names` enable the filters of `ReviewFilter` (b) and (c); `unit="film"` makes each tconst one document,
    `unit="franchise"` makes films sharing a `collection` one document (films without one are their own unit).
    The >= 3 units requirement is `log_odds(min_count=3)` over those document frequencies.
    """
    if not items or k <= 0 or not background:
        return []
    loved = _loved_mask(items)
    target_items = _recent_loved_items(items, loved)
    target_items = [h for h in target_items if h.review]
    target_reviews = [h.review for h in target_items]
    if len(target_reviews) < MIN_TARGET_REVIEWS:
        return []

    langs = [detect_language(r) for r in target_reviews]
    es_n = sum(lang == "es" for lang in langs)
    en_n = len(langs) - es_n
    lang: Literal["es", "en"] = "es" if es_n >= en_n else "en"

    author_fp = reviews_fingerprint(h.review for h in items)
    bg_raw = background.counts(lang, exclude=author_fp)
    if not bg_raw:
        return []
    bg: Counter[str] = Counter()
    for word, count in bg_raw.items():  # same per-form summing as _folded_df
        bg[fold(word, lang)] += count

    flt = ReviewFilter(lang, (h.review for h in items if h.review), film_text, proper_names) \
        if film_text is not None or proper_names else None
    toks = (lambda h: flt.tokens(h.tconst, h.review)) if flt else (lambda h: tokenize(h.review))
    def unit_docs(hs: list[HistoryItem]) -> Iterable[list[str]]:  # target and non-loved contrast use the same unit
        docs: dict[str, list[str]] = {}
        for n, h in enumerate(hs):
            key = {"review": str(n), "film": h.tconst}.get(unit) or (collection or {}).get(h.tconst, h.tconst)
            docs.setdefault(key, []).extend(toks(h))
        return docs.values()

    target_df = _folded_df_docs(unit_docs(target_items), lang)
    surface: dict[str, Counter[str]] = {}
    for h in target_items:
        for w in toks(h):
            surface.setdefault(fold(w, lang), Counter())[w] += 1
    all_loved = [h.review for h, is_loved in zip(items, loved) if is_loved and h.review]
    for review in all_loved:  # older loved reviews may use forms the recent ones don't; quotes scan them all
        for w in tokenize(review):  # unfiltered: only forms with a zero count, so shown words are unaffected
            surface.setdefault(fold(w, lang), Counter())[w] += 0

    z_bg = log_odds(target_df, bg)
    if not z_bg:
        return []

    other = [h for h, is_loved in zip(items, loved) if not is_loved and h.review and h.review.strip()]
    if len(other) >= MIN_OTHER_REVIEWS:
        other_df = _folded_df_docs(unit_docs(other), lang)
        if other_df:
            z_author = log_odds(target_df, other_df)
            if z_author:
                z_bg = {w: z for w, z in z_bg.items() if z_author.get(w, 0.0) > 0.0}

    ranked = sorted(((w, z) for w, z in z_bg.items() if z > 0.0), key=lambda x: (-x[1], x[0]))
    out = []
    for stem, _ in ranked[:k]:
        forms = surface.get(stem, Counter({stem: 1}))
        shown = min(forms, key=lambda f: (-forms[f], f))  # most used in recent loved reviews
        out.append((shown, frozenset(forms)))
    return out


def quote(review: str, words: list[str], max_chars: int = 240) -> tuple[str, list[str]]:
    """Excerpt centered on the first distinctive word, cut at word boundaries, with present words."""
    text = re.sub(r"\s+", " ", _clean_text(review or "")).strip()
    if not text:
        return "", []

    word_set = set(words)
    matches: list[tuple[int, int, str]] = []
    for m in _DISPLAY_WORD_RE.finditer(text):
        norm = _normalize_preserve_enie(m.group(0))
        if norm in word_set:
            matches.append((m.start(), m.end(), norm))

    if len(text) <= max_chars:
        present_set = {w for _, _, w in matches}
        return text, [w for w in words if w in present_set]

    if not matches:
        budget = max(1, max_chars - 1)
        end = budget
        space = text.rfind(" ", 0, budget + 1)
        if space > 0:
            end = space
        return text[:end].rstrip() + "…", []

    m_start, m_end, _ = matches[0]
    center = (m_start + m_end) // 2
    start = max(0, center - max_chars // 2)
    end = start + max_chars
    if end > len(text):
        end = len(text)
        start = max(0, end - max_chars)

    if start > 0:
        next_space = text.find(" ", start)
        if next_space != -1 and next_space + 1 <= m_start:
            start = next_space + 1
    if end < len(text):
        prev_space = text.rfind(" ", start, end)
        if prev_space != -1 and prev_space >= m_end:
            end = prev_space

    # Trim to respect max_chars when ellipses are added
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    while len(prefix) + (end - start) + len(suffix) > max_chars:
        if end > m_end:
            prev_space = text.rfind(" ", start, end - 1)
            if prev_space != -1 and prev_space >= m_end:
                end = prev_space
                suffix = "…"
                continue
        if start < m_start:
            next_space = text.find(" ", start + 1)
            if next_space != -1 and next_space + 1 <= m_start:
                start = next_space + 1
                prefix = "…"
                continue
        break

    fragment = f"{prefix}{text[start:end].strip()}{suffix}"
    if len(fragment) > max_chars:  # unbreakable runs (no spaces) can defeat the word-boundary trimming
        fragment = fragment[: max_chars - 1].rstrip() + "…"
    present_set = {w for s, e, w in matches if s >= start and e <= end} & set(tokenize(fragment))
    return fragment, [w for w in words if w in present_set]


def load_background(data_dir: Path | str) -> ReviewBackground:
    """Load review_background.json from data_dir; return empty ReviewBackground if missing."""
    path = Path(data_dir) / "review_background.json"
    if not path.exists():
        return ReviewBackground()
    try:
        raw = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):  # a corrupt background behaves as a missing one
        return ReviewBackground()
    return ReviewBackground(sources=raw.get("sources", {}))


# Display gate of D-153, chosen after looking at 8 exports and 4 critics (a product decision, not a validated result):
# short loved reviews (jokes, one-liners) gave filler words or noise for people who barely write
MIN_REVIEW_CHARS = 100
MIN_VOICE_REVIEWS = 15
MIN_VOICE_WORDS = 8
MIN_QUOTE_WORDS = 2
_HEADER_RE = re.compile(r"^(?:\s+|\d{4}\s+ranked\b|[^\w\s¿¡\"“«(\[]+)+", re.IGNORECASE)


def _strip_header(review: str) -> str:
    """Drop leading list headers ("2023 Ranked") and emoji runs that Letterboxd reviews often start with."""
    return _HEADER_RE.sub("", review or "", count=1)


def review_voice(
    items: list[HistoryItem],
    background: ReviewBackground,
    max_words: int = 12,
    max_quotes: int = 3,
    **filters,
) -> ReviewVoice | None:
    """Distinctive words and up to 3 citable loved-review fragments for ProfileView.

    `filters` are the D-244 opt-ins of `distinctive_word_forms` (unit, film_text, proper_names, collection).
    """
    if not items or not background or max_words <= 0 or max_quotes <= 0:
        return None
    long_enough = lambda r: bool(r) and len(_clean_text(r).strip()) >= MIN_REVIEW_CHARS
    loved = _loved_mask(items)
    # D-260: the length filter only applies to quotes and to the review-count gate, not to the word count
    if sum(1 for h, is_loved in zip(items, loved) if is_loved and long_enough(h.review)) < MIN_VOICE_REVIEWS:
        return None
    word_forms = distinctive_word_forms(items, background, k=max_words, **filters)
    if len(word_forms) < MIN_VOICE_WORDS:
        return None
    words = [shown for shown, _ in word_forms]
    shown_of = {form: shown for shown, forms in word_forms for form in forms}
    all_forms = sorted(shown_of)

    candidates: list[tuple[int, int, int, str, str, list[str]]] = []
    for h, is_loved in zip(items, loved):
        if not is_loved or not long_enough(h.review):
            continue
        text, present_forms = quote(_strip_header(h.review), all_forms)
        present = sorted(dict.fromkeys(shown_of[f] for f in present_forms), key=words.index)
        if len(present) < MIN_QUOTE_WORDS:
            continue
        date_key = (0, -h.watched_date.toordinal()) if h.watched_date is not None else (1, 0)
        candidates.append((-len(present), date_key[0], date_key[1], h.tconst, text, present))

    candidates.sort()
    quotes: list[ReviewQuote] = []
    seen_tconsts: set[str] = set()
    for _, _, _, tconst, text, present in candidates:
        if tconst in seen_tconsts:
            continue
        seen_tconsts.add(tconst)
        quotes.append(ReviewQuote(tconst=tconst, text=text, words=present))
        if len(quotes) >= max_quotes:
            break

    return ReviewVoice(words=words, quotes=quotes)  # words alone when no quote holds MIN_QUOTE_WORDS
