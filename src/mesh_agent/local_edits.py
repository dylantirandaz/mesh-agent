"""Plan exact, ordered replacements against one local document before publishing."""

from __future__ import annotations

from dataclasses import dataclass
import re


_EOL = re.compile(r"\r\n?|\n")
Hunks = list[tuple[str, str]]


@dataclass(frozen=True)
class _Change:
    start: int
    stop: int
    value: str


def _raw_offset(text: str, offset: int) -> int:
    """Convert a position in a universal-newline read back to the original string."""
    for pair in re.finditer("\r\n", text):
        if pair.start() >= offset:
            break
        offset += 1
    return offset


def _replacement(text: str, old: str, new: str, *, default_eol: str | None = None) -> _Change:
    # read() presents LF between lines. Explicit carriage returns request an
    # exact literal match. Never match just half of a CRLF pair.
    logical = "\r" in text and "\n" in old and "\r" not in old
    search = text.replace("\r\n", "\n").replace("\r", "\n") if logical else text
    start = search.find(old)
    if start < 0:
        raise ValueError("old_text not found. Read the file again to check the exact text.")
    if search.find(old, start + 1) >= 0:
        raise ValueError("old_text matched more than once. Include enough context to make it unique.")
    stop = start + len(old)
    if logical:
        start, stop = _raw_offset(text, start), _raw_offset(text, stop)
    elif (start and text.startswith("\r\n", start - 1)) or text.startswith("\r\n", stop - 1):
        raise ValueError("old_text splits a CRLF line break. Include the full line break.")

    if ("\r" in text or default_eol is not None) and "\n" in new and "\r" not in new:
        # Carry each replaced separator forward in order. Additional lines
        # inherit the ending of the line being edited, including at EOF.
        breaks = iter(m[0] for m in _EOL.finditer(text, start, stop))
        following = _EOL.search(text, stop)
        if following:
            fallback = following[0]
        elif "\r" in text:
            last = max(text.rfind("\n"), text.rfind("\r"))
            fallback = "\r\n" if last > 0 and text[last - 1:last + 1] == "\r\n" else text[last]
        else:
            fallback = default_eol or "\n"
        new = re.sub("\n", lambda _: next(breaks, fallback), new)
    return _Change(start, stop, new)


def _compose(before: str, changes: list[_Change], edit: _Change) -> list[_Change]:
    """Map an ordered edit back to original coordinates, including edited insertions."""
    # Each previous change shifts the original coordinates after it. If a
    # later hunk touches an insertion, merge the two and keep its untouched ends.
    left, right = edit.start, edit.stop
    shift = shift_before = 0
    kept = []
    for old in changes:
        a = old.start + shift
        b = a + len(old.value)
        if a >= edit.stop:
            kept.append(old)
            continue
        shift += len(old.value) - (old.stop - old.start)
        if b <= edit.start:
            shift_before = shift
            kept.append(old)
        else:
            left, right = min(left, a), max(right, b)
    value = before[left:edit.start] + edit.value + before[edit.stop:right]
    kept.append(_Change(left - shift_before, right - shift, value))
    return sorted(kept, key=lambda c: c.start)


def plan_edits(original: str, calls: list[Hunks]) -> tuple[str, list[tuple[int, int]]]:
    """Sequential hunks per call, independent calls per file, final character spans."""
    default_eol = "\r\n" if "\r\n" in original else ("\r" if "\r" in original else None)
    patches: list[_Change] = []
    for index, hunks in enumerate(calls, 1):
        current = original
        changes: list[_Change] = []
        for number, (old, new) in enumerate(hunks, 1):
            try:
                edit = _replacement(current, old, new, default_eol=default_eol)
            except ValueError as exc:
                prefix = f"call {index} " if len(calls) > 1 else ""
                prefix += f"hunk {number} " if len(hunks) > 1 else ""
                raise ValueError(f"{prefix}{exc}") from None
            changes = _compose(current, changes, edit)
            if number < len(hunks):
                current = current[:edit.start] + edit.value + current[edit.stop:]
        patches.extend(changes)

    parts, spans = [], []
    cursor = shift = 0
    for change in sorted(patches, key=lambda c: c.start):
        if change.start < cursor:
            raise ValueError("Parallel edits overlap. Combine dependent changes in one ordered edits list.")
        parts.extend((original[cursor:change.start], change.value))
        start = change.start + shift
        spans.append((start, start + len(change.value)))
        shift += len(change.value) - (change.stop - change.start)
        cursor = change.stop
    parts.append(original[cursor:])
    return "".join(parts), spans
