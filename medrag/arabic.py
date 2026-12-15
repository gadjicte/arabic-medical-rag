"""Arabic text normalisation and light stemming.

The corpus is colloquial Egyptian/Levantine medical text written by patients:
diacritics are rare, but spelling is inconsistent (أ/إ/آ/ا, ى/ي, ة/ه) and
common prefixes and suffixes carry little meaning for retrieval. Both BM25 and
the dense encoder see this normalised form, so the two retrievers work over the
same vocabulary.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

from .config import TextConfig

# Tashkeel, Quranic annotation marks, superscript alef and tatweel.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_NON_WORD = re.compile(r"[^\w\s]")
_WHITESPACE = re.compile(r"\s+")
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_PERSIAN = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

_LETTER_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
    }
)

# A short list of very frequent Arabic function words. It is deliberately
# conservative: words that carry medical meaning (e.g. "الم", "دم") stay in.
STOPWORDS: frozenset[str] = frozenset(
    """
    من في على عن الى إلى مع هذا هذه ذلك تلك التي الذي الذين اللذين هو هي هم هن انا أنا انت أنت
    انه أنه انها أنها كان كانت يكون تكون قد لقد ما ماذا لماذا كيف متى اين أين هل لا لم لن
    كل بعض غير بين عند لدى منذ حتى او أو ثم لكن بل ان أن إن اذا إذا كما اي أي كلما ايضا أيضا
    جدا جدًا دائما دوما احيانا أحيانا الان الآن عندي عندى عندنا عندك لي لدي لدى به بها له لها
    لهم فيه فيها فيهم عليه عليها عليهم منه منها منهم الي إليه اليه وكان وكانت هذا هذه هذة
    يعني بس كمان برضو كده كدا زي مش مو ماكو فيه فيي صار صارت صرلي صارلي بقالي بقاله
    اريد أريد ابي أبغى عايز عاوز ممكن لو عشان علشان لان لأن حيث وقد وكان هناك هنالك
    the a an of and or to in on for is are was were what how why when where do does did
    """.split()
)

_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")
_SUFFIXES = ("ها", "هم", "هن", "كم", "نا", "ات", "ون", "ين", "يه", "ية", "ه")


def normalize(text: str, *, normalize_letters: bool = True) -> str:
    """Return a normalised copy of `text` (no diacritics, unified letters)."""
    if not isinstance(text, str):
        return ""
    out = unicodedata.normalize("NFKC", text)
    out = out.translate(_ARABIC_INDIC).translate(_PERSIAN)
    out = _DIACRITICS.sub("", out)
    if normalize_letters:
        out = out.translate(_LETTER_MAP)
    out = _NON_WORD.sub(" ", out)
    out = _WHITESPACE.sub(" ", out)
    return out.strip().lower()


def light_stem(token: str) -> str:
    """Strip one common prefix and one common suffix from an Arabic token.

    Only applied when the remaining stem still has at least three characters,
    so short words are left alone.
    """
    for prefix in _PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            token = token[len(prefix) :]
            break
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token


# Stopwords are matched on the normalised form too, so "على" and "علي" are both
# recognised as the same function word.
_STOPWORDS_NORMALISED = frozenset(normalize(word) for word in STOPWORDS)


def tokenize(text: str, cfg: TextConfig | None = None) -> list[str]:
    """Split normalised text into index terms."""
    cfg = cfg or TextConfig()
    normalised = normalize(text, normalize_letters=cfg.normalize)
    tokens: list[str] = []
    for raw in normalised.split():
        if len(raw) < cfg.min_token_chars:
            continue
        if cfg.strip_stopwords and (raw in STOPWORDS or raw in _STOPWORDS_NORMALISED):
            continue
        token = light_stem(raw) if cfg.light_stem else raw
        if cfg.strip_stopwords and (token in STOPWORDS or token in _STOPWORDS_NORMALISED):
            continue
        if len(token) < cfg.min_token_chars:
            continue
        tokens.append(token)
    return tokens


def tokenize_many(texts: Iterable[str], cfg: TextConfig | None = None) -> list[list[str]]:
    return [tokenize(text, cfg) for text in texts]


def token_set(text: str, cfg: TextConfig | None = None) -> set[str]:
    return set(tokenize(text, cfg))


def jaccard(a: Sequence[str] | set[str], b: Sequence[str] | set[str]) -> float:
    """Jaccard similarity between two token collections.

    Both arguments must already be token collections (lists of tokens or sets),
    not raw strings: passing a string would compare characters.
    """
    if isinstance(a, str) or isinstance(b, str):
        raise TypeError("jaccard() takes token collections, not strings; call token_set() first")
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
