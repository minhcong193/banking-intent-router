"""Chuẩn hoá câu hỏi trước khi đưa vào TF-IDF."""

import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Từ phủ định làm đổi nghĩa câu ("card working" khác "card not working") nên không được bỏ.
NEGATIONS = frozenset({"no", "not", "nor", "never", "none", "nothing", "nobody", "neither"})
# Từ để hỏi phân biệt ý định ("where is my refund" khác "how do I get a refund").
QUESTION_WORDS = frozenset({"how", "why", "where", "when", "what", "which", "who"})
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - NEGATIONS - QUESTION_WORDS - {"cannot"})

_CONTRACTIONS = [
    (re.compile(r"\bcan't\b|\bcannot\b"), "can not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'d\b"), " would"),
]
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})
_CURRENCY = re.compile(r"[£$€¥]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Đưa câu về dạng thống nhất: chữ thường, tách phủ định, gộp số và ký hiệu tiền.

    >>> normalize("I can't use my £20 card!!")
    'i can not use my currency number card!!'
    """
    text = unicodedata.normalize("NFKC", text).lower().translate(_APOSTROPHES)
    for pattern, replacement in _CONTRACTIONS:
        text = pattern.sub(replacement, text)
    text = _CURRENCY.sub(" currency ", text)
    text = _NUMBER.sub(" number ", text)
    return _SPACES.sub(" ", text).strip()
