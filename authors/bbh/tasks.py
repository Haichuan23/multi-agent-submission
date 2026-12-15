"""Answer typing, extraction, and scoring for BBH (no LLM calls).

All helpers are pure and importable. ``score_answer`` returns 1.0 / 0.0.
"""

from __future__ import annotations

import re

_MC_TARGET_RE = re.compile(r"^\([A-Z]\)$")
# "So the answer is X." / "the answer is X" / "Answer: X" (case-insensitive).
_ANSWER_MARKER_RE = re.compile(
    r"(?:the\s+answer\s+is|answer\s*:)\s*(.+?)\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
_OPTION_LETTER_RE = re.compile(r"\(([A-Z])\)")


def is_multiple_choice(target: str) -> bool:
    """True iff ``target`` looks like ``(A)`` ... ``(Z)``."""
    return bool(_MC_TARGET_RE.match(target.strip()))


def _strip_wrappers(text: str) -> str:
    text = text.strip()
    # Repeatedly drop trailing periods and surrounding markdown bold / quotes.
    changed = True
    while changed and text:
        changed = False
        new = text.strip().rstrip(".").strip()
        if new != text:
            text, changed = new, True
        for left, right in (("**", "**"), ('"', '"'), ("'", "'"), ("`", "`")):
            if text.startswith(left) and text.endswith(right) and len(text) > len(left) + len(right) - 1:
                text = text[len(left): len(text) - len(right)].strip()
                changed = True
    return text.strip()


def extract_answer(text: str) -> str:
    """Pull the final answer from MAS / aggregator output.

    Honors the BBH convention "So the answer is X." / "the answer is X" /
    "Answer: X" (case-insensitive, LAST match wins). Falls back to the last
    non-empty line. Surrounding ``**``, quotes, and trailing punctuation are
    stripped.
    """
    if not text:
        return ""
    matches = list(_ANSWER_MARKER_RE.finditer(text))
    if matches:
        candidate = matches[-1].group(1)
        return _strip_wrappers(candidate)
    # Fall back to the last non-empty line.
    for line in reversed(text.splitlines()):
        if line.strip():
            return _strip_wrappers(line)
    return ""


def _normalize(text: str) -> str:
    """Lowercase, strip surrounding punctuation/whitespace, collapse internal ws."""
    text = text.strip().lower()
    text = text.strip(" \t\n\r.,;:!?\"'`*()[]{}")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_option_letter(prediction_text: str, extracted: str) -> str | None:
    """Find an option letter (A-Z) in the prediction, preferring near the answer."""
    # Prefer a (X) token inside the extracted answer.
    match = _OPTION_LETTER_RE.search(extracted)
    if match:
        return match.group(1)
    # A standalone capital letter in the extracted answer.
    stripped = extracted.strip().strip(".)( ").strip()
    if re.fullmatch(r"[A-Z]", stripped):
        return stripped
    # Otherwise the LAST (X) token anywhere in the full prediction.
    letters = _OPTION_LETTER_RE.findall(prediction_text)
    if letters:
        return letters[-1]
    return None


def score_answer(prediction_text: str, target: str) -> float:
    """Return 1.0 if the prediction matches the target, else 0.0."""
    target = str(target)
    extracted = extract_answer(prediction_text)

    if is_multiple_choice(target):
        target_letter = target.strip().strip("()").strip()
        pred_letter = _extract_option_letter(prediction_text, extracted)
        return 1.0 if pred_letter is not None and pred_letter == target_letter else 0.0

    norm_target = _normalize(target)
    # Compare the marker-extracted answer, then the whole prediction's last line.
    candidates = {_normalize(extracted)}
    whole = extract_answer(prediction_text)
    candidates.add(_normalize(whole))
    return 1.0 if norm_target in candidates and norm_target != "" else 0.0
