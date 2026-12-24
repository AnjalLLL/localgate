"""Text splitting for conversation history, code context and web pages.

A sliding window over words: simple, fast, and no tokenizer to load. "Word" can't just mean
"what lies between spaces", though. Chinese, Japanese and Thai don't put spaces between
words, and minified code or base64 has none at all, so a whole document could count as one
word and reach the embedding model in one piece. Such text is measured by its length instead.
"""

from __future__ import annotations

import re

# Scripts written without spaces between words: Thai, Lao, Myanmar, Khmer, then CJK
# punctuation, kana, ideographs and full-width forms. Korean is absent: it uses spaces.
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff"
    "\u3001-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uf900-\ufaff\uff00-\uffef\U00020000-\U0003ffff"
)
_PIECE = re.compile(rf"[{_UNSPACED}]|[^\s{_UNSPACED}]+")

# Longer than nearly every real word, so prose in a spaced language is still counted in words.
_LONGEST_WORD = 24
# What counts as one word inside a longer run. Short, because code and base64 use far more
# tokens per character than prose does.
_RUN_STEP = 8


def _word_spans(text: str) -> list[tuple[int, int]]:
    """Where each "word" of the text starts and ends."""
    spans: list[tuple[int, int]] = []
    for match in _PIECE.finditer(text):
        start, end = match.span()
        if end - start <= _LONGEST_WORD:
            spans.append((start, end))
        else:
            spans.extend((at, min(at + _RUN_STEP, end)) for at in range(start, end, _RUN_STEP))
    return spans


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> list[str]:
    """Split text into chunks of at most ``chunk_size`` words, ``overlap`` of them shared.

    Chunks are slices of the original text, so newlines and indentation survive.
    """
    spans = _word_spans(text)
    if not spans:
        return []
    if len(spans) <= chunk_size:
        return [text]

    chunks = []
    step = max(chunk_size - overlap, 1)
    for first in range(0, len(spans), step):
        last = min(first + chunk_size, len(spans)) - 1
        chunks.append(text[spans[first][0] : spans[last][1]])
        if last == len(spans) - 1:
            break
    return chunks
