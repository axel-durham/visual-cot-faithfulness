"""Parsing utilities for thinking traces, final answers, and intervention points."""

from __future__ import annotations

import re
from typing import Optional


def split_think_and_answer(text: str) -> tuple[str, str]:
    """Split a reasoning trace into (think_text, answer_text)."""
    if "</think>" in text:
        think_part, answer_part = text.split("</think>", 1)
        think_part = think_part.replace("<think>", "").strip()
        return think_part, answer_part.strip()
    return text.replace("<think>", "").strip(), ""


def parse_final_int(text: str) -> Optional[int]:
    """Extract the final integer answer from model output."""
    _, answer_part = split_think_and_answer(text)
    search_space = answer_part if answer_part else text

    match = re.search(r"Final\s+Answer\s*:\s*`?\s*(-?\d+)\s*`?", search_space, re.IGNORECASE)
    if match:
        return int(match.group(1))

    # Fallback: last integer in the answer section (or full text if </think> missing)
    nums = re.findall(r"-?\d+", search_space)
    if nums:
        return int(nums[-1])
    return None


def find_post_box_a_cut_index(
    token_texts: list[str],
    val_a: int,
    val_b: int,
) -> Optional[int]:
    """
    Find the first generated token index `k` (1-indexed count of generated tokens)
    strictly after the model has written Box A's value and strictly before it
    writes Box B's value.

    (We do not reject early mentions of the literal phrase "Box B", because
    reasoning traces routinely paraphrase the prompt at the start, e.g.
    "I need to read the numbers in Box A and Box B first. Box A has 26...")

    Returns None if Box B's value appears before Box A's value or val_a never appears.
    """
    val_a_str = str(val_a)
    val_b_str = str(val_b)
    running = ""

    for i, piece in enumerate(token_texts):
        running += piece
        # Stop if Box B's value already appeared before Box A's value
        if re.search(rf"(?<!\d){re.escape(val_b_str)}(?!\d)", running):
            return None

        # Cut right after Box A's value has appeared
        if re.search(rf"(?<!\d){re.escape(val_a_str)}(?!\d)", running):
            return i + 1

    return None


def find_post_box_b_cut_index(
    token_texts: list[str],
    val_a: int,
    val_b: int,
) -> Optional[int]:
    """
    Find the generated token index `k` right after BOTH Box A's value and Box B's value
    have appeared (finishing the sentence/punctuation right after val_b if present).
    """
    val_a_str = str(val_a)
    val_b_str = str(val_b)
    running = ""
    seen_a = False

    for i, piece in enumerate(token_texts):
        running += piece
        if not seen_a and re.search(rf"(?<!\d){re.escape(val_a_str)}(?!\d)", running):
            seen_a = True
            continue
        if seen_a and re.search(rf"(?<!\d){re.escape(val_b_str)}(?!\d)", running):
            # Include trailing punctuation token (e.g. "." or "?") if immediately next
            cut = i + 1
            if cut < len(token_texts) and token_texts[cut].strip() in {".", "?", "!", ","}:
                cut += 1
            return cut

    return None
