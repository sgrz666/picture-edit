"""Recover region-score probabilities only from aligned, isolated JSON digits."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
import json
import math


_DECODER = json.JSONDecoder()
_JSON_SPACE = " \t\r\n"
_JSON_SPACE_BYTES = _JSON_SPACE.encode("ascii")
_DIGITS = {str(score).encode("ascii"): score for score in range(5)}


def _skip_space(text: str, start: int) -> int:
    while start < len(text) and text[start] in _JSON_SPACE:
        start += 1
    return start


def _json_children(text: str, start: int) -> Iterator[tuple[str | None, object, int, int]]:
    """Read immediate members or elements of a JSON container with value spans."""
    opening = text[start]
    if opening not in "{[":
        raise ValueError("Expected a JSON object or array")
    closing = "}" if opening == "{" else "]"
    index = _skip_space(text, start + 1)
    while text[index] != closing:
        key = None
        if opening == "{":
            key, key_end = _DECODER.raw_decode(text, index)
            separator = _skip_space(text, key_end)
            if not isinstance(key, str) or text[separator] != ":":
                raise ValueError("Expected a JSON member name and colon")
            index = _skip_space(text, separator + 1)

        value, end = _DECODER.raw_decode(text, index)
        yield key, value, index, end
        index = _skip_space(text, end)
        if text[index] == closing:
            return
        if text[index] != ",":
            raise ValueError("Expected a JSON member separator")
        index = _skip_space(text, index + 1)


def _score_offsets(text: str) -> dict[str, tuple[int, int]]:
    offsets = {}
    for key, _, regions_start, _ in _json_children(text, _skip_space(text, 0)):
        if key != "regions":
            continue
        for _, region, region_start, _ in _json_children(text, regions_start):
            if not isinstance(region, dict) or not isinstance(region.get("region_id"), str):
                continue
            for member, score, start, end in _json_children(text, region_start):
                if member == "score" and type(score) is int and end == start + 1 and score in range(5):
                    offsets[region["region_id"]] = (score, len(text[:start].encode("utf-8")))
    return offsets


def _token_bytes(token: Mapping) -> bytes | None:
    emitted = token.get("bytes")
    if isinstance(emitted, (bytes, bytearray)):
        return bytes(emitted)
    if isinstance(emitted, (list, tuple)) and all(type(byte) is int and 0 <= byte <= 255 for byte in emitted):
        return bytes(emitted)
    piece = token.get("token")
    if emitted is None and isinstance(piece, str):
        try:
            return piece.encode("utf-8")
        except UnicodeEncodeError:
            return None
    return None


def _aligned_digit_tokens(text: bytes, logprobs: Sequence[Mapping]) -> dict[int, Mapping]:
    digit_tokens = {}
    offset = 0
    for token in logprobs:
        if not isinstance(token, Mapping):
            return {}
        piece = _token_bytes(token)
        if piece is None or not text.startswith(piece, offset):
            return {}
        if piece.strip(_JSON_SPACE_BYTES) in _DIGITS:
            digit_offset = offset + len(piece) - len(piece.lstrip(_JSON_SPACE_BYTES))
            digit_tokens[digit_offset] = token
        offset += len(piece)
    return digit_tokens if offset == len(text) else {}


def _expected_score(token: Mapping) -> float | None:
    alternatives = token.get("top_logprobs") or ()
    if not isinstance(alternatives, Sequence):
        return None
    probabilities = {}
    for candidate in (*alternatives, token):
        if not isinstance(candidate, Mapping):
            return None
        piece = _token_bytes(candidate)
        digit = None if piece is None else _DIGITS.get(piece.strip(_JSON_SPACE_BYTES))
        if digit is None or digit in probabilities:
            continue
        logprob = candidate.get("logprob")
        if type(logprob) not in (int, float) or not -math.inf < logprob <= 0:
            return None
        try:
            probabilities[digit] = math.exp(logprob)
        except OverflowError:
            return None

    coverage = math.fsum(probabilities.values())
    if 0.9 <= coverage <= 1.0 + 1e-6:
        return math.fsum(digit * probability for digit, probability in probabilities.items()) / coverage
    return None


def attach_expected_scores(text: str, logprobs: Sequence[Mapping], critique: dict) -> dict:
    """Copy a parsed critique and attach grounded region scores or discrete fallbacks."""
    result = deepcopy(critique)
    offsets, tokens = {}, {}
    if logprobs:
        try:
            tokens = _aligned_digit_tokens(text.encode("utf-8"), logprobs)
            if tokens:
                offsets = _score_offsets(text)
        except (IndexError, ValueError):
            pass

    for row in result["regions"]:
        score = row["score"] if row["evaluable"] else None
        # Never clobber continuous expected scores already compiled from self-reported distributions.
        if (
            row.get("score_source") == "self_reported_probability_expectation"
            and row.get("score_value") is not None
        ):
            continue
        row["score_value"] = None if score is None else float(score)
        row["score_source"] = "discrete"

        if row.get("hand_attributes") is not None:
            from .schema import hand_value
            row["score_value"] = hand_value(row)
            row["score_source"] = "hand_attributes"
            continue
        position = offsets.get(row["region_id"])
        if position is None or score != position[0] or position[1] not in tokens:
            continue
        expected = _expected_score(tokens[position[1]])
        if expected is not None:
            row["score_value"] = expected
            row["score_source"] = "logprob_expected"
    return result
