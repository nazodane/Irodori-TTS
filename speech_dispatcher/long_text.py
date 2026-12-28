"""Segment long Speech Dispatcher transcripts into sentence-sized synthesis chunks.

Paragraphs break at line breaks and sentences at Japanese sentence punctuation or
whitespace-terminated ASCII punctuation. Overlong sentences are halved at the comma or
whitespace nearest their center while never cutting inside annotation tags.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

SENTENCE_PAUSE_SECONDS = 0.3
PARAGRAPH_PAUSE_SECONDS = 0.7

_ANNOTATION_TAG = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")
_TAG_NAME = re.compile(r"<\s*(/?)\s*([^\s/>]+)")
_FULLWIDTH_SENTENCE_END = frozenset("。？！")
_ASCII_SENTENCE_END = frozenset(".!?")
_SENTENCE_END = _FULLWIDTH_SENTENCE_END | _ASCII_SENTENCE_END
_CLOSING_PUNCTUATION = frozenset("」』）】〕〉》\"'")


@dataclass(frozen=True)
class TextChunk:
    """One synthesis unit and the paragraph it belongs to."""

    text: str
    paragraph: int


def _analyze_protection(text: str) -> tuple[bytearray, list[tuple[int, int]]]:
    """Return a protection mask per character and the outer scoped tag spans.

    All tag markup is protected. Scoped tags (``<whisper>...</whisper>`` and similar
    paired tags) protect their whole span so a later split cannot break a pair.
    """
    mask = bytearray(len(text))
    scopes: list[tuple[int, int]] = []
    stack: list[tuple[str, int]] = []
    for match in _ANNOTATION_TAG.finditer(text):
        start, end = match.span()
        mask[start:end] = b"\x01" * (end - start)
        unit = match.group()
        if not unit.startswith("<"):
            continue
        parsed = _TAG_NAME.match(unit)
        if parsed is None:
            continue
        closing = bool(parsed.group(1))
        name = parsed.group(2).lower()
        if closing:
            for index in range(len(stack) - 1, -1, -1):
                if stack[index][0] == name:
                    open_start = stack[index][1]
                    scopes.append((open_start, end))
                    del stack[index:]
                    break
        elif not unit.endswith("/>"):
            stack.append((name, start))

    # An unclosed scoped tag still protects the rest of the text from splits.
    scopes.extend((start, len(text)) for _name, start in stack)

    if scopes:
        scopes.sort()
        merged: list[tuple[int, int]] = []
        for start, end in scopes:
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        scopes = merged
        for start, end in scopes:
            mask[start:end] = b"\x01" * (end - start)
    return mask, scopes


def _strip_tags(text: str) -> str:
    return _ANNOTATION_TAG.sub("", text)


def _has_spoken(text: str) -> bool:
    return bool(_strip_tags(text).strip())


def _split_raw_paragraphs(text: str) -> list[str]:
    mask, _scopes = _analyze_protection(text)
    paragraphs: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        if not mask[index] and text[index] in "\r\n":
            end = index
            if text[index] == "\r" and index + 1 < length and text[index + 1] == "\n":
                end = index
                index += 2
            else:
                index += 1
            paragraphs.append(text[start:end])
            start = index
        else:
            index += 1
    paragraphs.append(text[start:])
    return paragraphs


def _consume_sentence_tail(text: str, index: int, mask: bytearray) -> int:
    length = len(text)
    while (
        index < length
        and not mask[index]
        and (text[index] in _SENTENCE_END or text[index] in _CLOSING_PUNCTUATION)
    ):
        index += 1
    return index


def _ascii_sentence_boundary(text: str, index: int, mask: bytearray) -> bool:
    look = index + 1
    length = len(text)
    while look < length and not mask[look] and text[look] in _CLOSING_PUNCTUATION:
        look += 1
    if look >= length:
        return True
    return text[look].isspace() or (not mask[look] and text[look] in _SENTENCE_END)


def _visible_ends_sentence(visible: str) -> bool:
    trimmed = visible.rstrip().rstrip("".join(_CLOSING_PUNCTUATION)).rstrip()
    return bool(trimmed) and trimmed[-1] in _SENTENCE_END


def _split_paragraph_sentences(paragraph: str) -> list[str]:
    mask, scopes = _analyze_protection(paragraph)
    scope_ends = dict(scopes)
    spans: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(paragraph)
    while index < length:
        scope_end = scope_ends.get(index)
        if scope_end is not None:
            visible = _strip_tags(paragraph[index:scope_end])
            index = scope_end
            if _visible_ends_sentence(visible):
                end = _consume_sentence_tail(paragraph, index, mask)
                spans.append((start, end))
                start = end
                index = end
            continue
        if mask[index]:
            index += 1
            continue
        char = paragraph[index]
        boundary = char in _FULLWIDTH_SENTENCE_END or (
            char in _ASCII_SENTENCE_END and _ascii_sentence_boundary(paragraph, index, mask)
        )
        if boundary:
            end = _consume_sentence_tail(paragraph, index + 1, mask)
            spans.append((start, end))
            start = end
            index = end
        else:
            index += 1
    if start < length:
        spans.append((start, length))

    trimmed: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        while span_start < span_end and paragraph[span_start].isspace():
            span_start += 1
        while span_end > span_start and paragraph[span_end - 1].isspace():
            span_end -= 1
        if span_start < span_end:
            trimmed.append((span_start, span_end))

    merged: list[list[int]] = []
    pending: tuple[int, int] | None = None
    for span_start, span_end in trimmed:
        if not _has_spoken(paragraph[span_start:span_end]):
            if merged:
                merged[-1][1] = span_end
            elif pending is None:
                pending = (span_start, span_end)
            else:
                pending = (pending[0], span_end)
            continue
        if pending is not None:
            span_start = pending[0]
            pending = None
        merged.append([span_start, span_end])
    if pending is not None and merged:
        merged[-1][1] = pending[1]
    return [paragraph[span_start:span_end].strip() for span_start, span_end in merged]


def segment_text(text: str) -> list[TextChunk]:
    """Split text into paragraph-numbered sentences without length-based splitting."""
    result: list[TextChunk] = []
    pending_tags = ""
    paragraph_index = 0
    for raw_paragraph in _split_raw_paragraphs(text):
        if not raw_paragraph.strip():
            continue
        if not _has_spoken(raw_paragraph):
            stripped = raw_paragraph.strip()
            if result:
                previous = result[-1]
                result[-1] = TextChunk(
                    text=f"{previous.text} {stripped}",
                    paragraph=previous.paragraph,
                )
            elif pending_tags:
                pending_tags = f"{pending_tags} {stripped}"
            else:
                pending_tags = stripped
            continue
        if pending_tags:
            raw_paragraph = f"{pending_tags} {raw_paragraph.lstrip()}"
            pending_tags = ""
        for sentence in _split_paragraph_sentences(raw_paragraph):
            result.append(TextChunk(text=sentence, paragraph=paragraph_index))
        paragraph_index += 1
    if pending_tags:
        if result:
            previous = result[-1]
            result[-1] = TextChunk(
                text=f"{previous.text} {pending_tags}",
                paragraph=previous.paragraph,
            )
        else:
            result.append(TextChunk(text=pending_tags, paragraph=0))
    return result


def _protected_split_position(text: str, mask: bytearray, position: int) -> tuple[str, str] | None:
    if position <= 0 or position >= len(text):
        return None
    if mask[position - 1] and mask[position]:
        return None
    left = text[:position].strip()
    right = text[position:].strip()
    if not left or not right or not _has_spoken(left) or not _has_spoken(right):
        return None
    return left, right


def split_sentence_once(text: str) -> tuple[str, str]:
    """Split one overlong sentence into two at the comma or whitespace nearest its center."""
    mask, _scopes = _analyze_protection(text)
    center = len(text) / 2.0

    comma_candidates: list[tuple[float, int, tuple[str, str]]] = []
    for index, char in enumerate(text):
        if char != "、" or mask[index]:
            continue
        halves = _protected_split_position(text, mask, index + 1)
        if halves is not None:
            comma_candidates.append((abs(index - center), index, halves))
    if comma_candidates:
        _distance, _index, halves = min(comma_candidates, key=lambda item: (item[0], item[1]))
        return halves

    space_candidates: list[tuple[float, int, tuple[str, str]]] = []
    for index, char in enumerate(text):
        if not char.isspace() or mask[index]:
            continue
        halves = _protected_split_position(text, mask, index)
        if halves is not None:
            space_candidates.append((abs(index - center), index, halves))
    if space_candidates:
        _distance, _index, halves = min(space_candidates, key=lambda item: (item[0], item[1]))
        return halves

    raise ValueError(
        "Sentence exceeds the synthesis limit and has no unprotected comma or whitespace to split at."
    )


def iter_sentence_to_fit(text: str, *, too_long: Callable[[str], bool]) -> Iterator[str]:
    """Yield the smallest ordered set of fitting halves, predicting lazily."""
    stack = [text]
    while stack:
        current = stack.pop()
        if not current.strip():
            continue
        if not too_long(current):
            yield current
            continue
        left, right = split_sentence_once(current)
        stack.append(right)
        stack.append(left)


def split_sentence_to_fit(text: str, *, too_long: Callable[[str], bool]) -> list[str]:
    """Recursively split a sentence into the smallest ordered set of fitting halves."""
    return list(iter_sentence_to_fit(text, too_long=too_long))


def split_text_for_synthesis(text: str, *, too_long: Callable[[str], bool]) -> list[TextChunk]:
    """Split paragraphs and sentences, then halve any sentence that still exceeds limits."""
    chunks: list[TextChunk] = []
    for segment in segment_text(text):
        for part in split_sentence_to_fit(segment.text, too_long=too_long):
            chunks.append(TextChunk(text=part, paragraph=segment.paragraph))
    return chunks
