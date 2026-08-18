"""Reward functions for GRPO VLM training on Qwen/Qwen3.5-4B.

Qwen3.5 natively uses ``<think>...</think>`` for chain-of-thought and places
the final answer after the closing ``</think>`` tag. The Qwen chat template
auto-prepends ``<think>\\n`` to every assistant turn, so the model's generated
completion always starts *inside* the think block and must emit exactly one
``</think>`` followed by the final answer.

Two binary rewards, pre-weighted so they sum to at most 1.0:

- ``format_reward``:      ``0.0`` or ``0.3`` — structure check (single
  ``</think>``, non-empty answer after it).
- ``correctness_reward``: ``0.0`` or ``0.7`` — normalized exact / numeric
  match between the final answer and ground truth.

Normalization includes a word-number → digit converter, so ``"three"``
matches ``"3"`` and ``"twenty one"`` matches ``"21"``. For numeric GTs, if
the whole normalized prediction isn't a pure number, the trailing token of
the prediction is parsed as well — this catches the common "The answer is
three" pattern without needing continuous rewards.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

FORMAT_WEIGHT = 0.3
CORRECTNESS_WEIGHT = 0.7

_THINK_CLOSE = "</think>"
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_ARTICLES = {"a", "an", "the"}

_WORD_NUMBERS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000,
}
_NEG_WORDS = {"negative", "minus"}


def _extract_text(completion) -> str:
    if isinstance(completion, list):
        return completion[0]["content"] if completion else ""
    return completion or ""


_LETTER_HYPHEN = re.compile(r"([a-z])-([a-z])")


def _word_phrase_to_int(phrase: str) -> Optional[int]:
    """Convert a word-number phrase (e.g. 'twenty one', 'one hundred thirty
    four') to an int. Returns None if any token is not a number word."""
    words = _LETTER_HYPHEN.sub(r"\1 \2", phrase).split()
    if not words:
        return None
    negative = False
    if words[0] in _NEG_WORDS:
        negative = True
        words = words[1:]
    if not words or any(w not in _WORD_NUMBERS for w in words):
        return None
    total = 0
    current = 0
    for w in words:
        v = _WORD_NUMBERS[w]
        if v >= 100:
            current = max(current, 1) * v
            total += current
            current = 0
        else:
            current += v
    total += current
    return -total if negative else total


def _replace_word_numbers(text: str) -> str:
    """Replace every maximal consecutive run of number-words in ``text`` with
    its digit form. Leaves everything else intact. Hyphens between letters
    (e.g. 'twenty-one') are split; hyphens adjacent to digits (e.g. '-3')
    are preserved so minus signs survive."""
    words = _LETTER_HYPHEN.sub(r"\1 \2", text).split()
    out: list[str] = []
    i = 0
    n = len(words)
    while i < n:
        # Optional 'negative'/'minus' prefix followed by at least one num word
        j = i
        if words[j] in _NEG_WORDS and j + 1 < n and words[j + 1] in _WORD_NUMBERS:
            j += 1
        start_of_nums = j
        while j < n and words[j] in _WORD_NUMBERS:
            j += 1
        if j > start_of_nums:  # at least one num word found
            num = _word_phrase_to_int(" ".join(words[i:j]))
            if num is not None:
                out.append(str(num))
                i = j
                continue
        out.append(words[i])
        i += 1
    return " ".join(out)


def _norm(s: str) -> str:
    s = s.lower().strip().strip(".!?,:;\"'")
    s = re.sub(r"[,\"']", " ", s)
    s = re.sub(r"\s+", " ", s)
    words = [w for w in s.split() if w not in _ARTICLES]
    return _replace_word_numbers(" ".join(words))


def _parse_num(s: str) -> Optional[float]:
    s = s.strip()
    m = _NUM_RE.fullmatch(s)
    return float(m.group()) if m else None


def _trailing_number(norm_text: str) -> Optional[float]:
    """Return the last token of ``norm_text`` as a float, if it parses.
    ``norm_text`` is expected to have already been run through ``_norm``, so
    word numbers like 'three' are already converted to '3'."""
    words = norm_text.split()
    if not words:
        return None
    return _parse_num(words[-1])


def _extract_final_answer(completion_text: str) -> str:
    """Return text after the last ``</think>``; empty string if absent."""
    idx = completion_text.rfind(_THINK_CLOSE)
    if idx == -1:
        return ""
    tail = completion_text[idx + len(_THINK_CLOSE):]
    return tail.replace("<|im_end|>", "").strip()


def format_reward(completions: Iterable, **_) -> list[float]:
    """Binary {0, 0.3}. Accepts iff exactly one ``</think>`` and a non-empty
    answer follows it."""
    scores: list[float] = []
    for comp in completions:
        text = _extract_text(comp)
        n_close = text.count(_THINK_CLOSE)
        answer = _extract_final_answer(text)
        ok = n_close == 1 and len(answer) >= 1
        scores.append(FORMAT_WEIGHT if ok else 0.0)
    return scores


def correctness_reward(prompts, completions, answer, **_) -> list[float]:
    """Binary {0, 0.7}. Extracts the final answer after ``</think>`` and
    awards full credit on normalized exact match, numeric-tolerance match,
    or trailing-number match for numeric ground truths."""
    rewards: list[float] = []
    for comp, gt in zip(completions, answer):
        text = _extract_text(comp)
        pred_raw = _extract_final_answer(text)
        if not pred_raw:
            rewards.append(0.0)
            continue

        pred = _norm(pred_raw)
        gt_norm = _norm(gt or "")
        if not pred or not gt_norm:
            rewards.append(0.0)
            continue

        gt_num = _parse_num(gt_norm)
        if gt_num is not None:
            # Numeric GT: try whole-pred parse first, then trailing-token parse
            pred_num = _parse_num(pred)
            if pred_num is None:
                pred_num = _trailing_number(pred)
            if pred_num is not None:
                rel = abs(pred_num - gt_num) / max(abs(gt_num), 1e-6)
                rewards.append(CORRECTNESS_WEIGHT if rel < 1e-3 else 0.0)
                continue
            rewards.append(0.0)
            continue

        rewards.append(CORRECTNESS_WEIGHT if pred == gt_norm else 0.0)

    if prompts and completions and rewards:
        first_text = _extract_text(completions[0])[:300].replace("\n", " ")
        print(
            f"[reward] gt={str(answer[0])[:80]!r}  completion_tail={first_text[-160:]!r}  "
            f"score={rewards[0]:.2f}"
        )
    return rewards
