import json
import math

import pytest


def _token(piece, probability=None, *, top=(), emitted=None):
    value = {"token": piece, "top_logprobs": list(top)}
    if probability is not None:
        value["logprob"] = math.log(probability)
    if emitted is not None:
        value["bytes"] = list(emitted)
    return value


def _attach(text, tokens):
    from src.pose_control.qwen21_semantic_rl.judge.logprob_score import attach_expected_scores

    return attach_expected_scores(text, tokens, json.loads(text))


_PREFIX = '{"regions":[{"region_id":"hand_l","evaluable":true,"score":'
_SUFFIX = '}]}'


def test_score_offsets_ignore_string_and_nested_scores():
    prefix = '{"overall":{"score":4},"regions":[{"diagnosis":"手部: \\"score\\":2","\\u0073core":'
    middle = ',"evaluable":true,"region_id":"手"},{"region_id":"face","evaluable":true,"score":'
    text = prefix + " 2\t" + middle + "4" + _SUFFIX
    tokens = [
        _token(prefix),
        _token(" 2\t", 0.4, top=[_token("3", 0.55)]),
        _token(middle),
        _token("4", 0.5, top=[_token("0", 0.45)]),
        _token(_SUFFIX),
    ]

    regions = _attach(text, tokens)["regions"]

    assert [row["region_id"] for row in regions] == ["手", "face"]
    assert [row["score_value"] for row in regions] == pytest.approx([2.45 / 0.95, 2.0 / 0.95])
    assert [row["score_source"] for row in regions] == ["logprob_expected"] * 2


def test_actual_emitted_bytes_can_split_a_utf8_character():
    prefix = '{"regions":[{"region_id":"'
    middle = '","evaluable":true,"score":'
    text = prefix + "手" + middle + "2" + _SUFFIX
    encoded = "手".encode("utf-8")
    tokens = [
        _token(prefix),
        _token("�", emitted=encoded[:1]),
        _token("�", emitted=encoded[1:]),
        _token(middle),
        _token("2", 0.45, top=[_token("4", 0.5, emitted=b"3")]),
        _token(_SUFFIX),
    ]

    row = _attach(text, tokens)["regions"][0]

    assert row["score_value"] == pytest.approx(2.4 / 0.95)
    assert row["score_source"] == "logprob_expected"


def test_duplicate_chosen_and_alternative_scores_count_once():
    tokens = [
        _token(_PREFIX),
        _token("2", 0.55, top=[_token("2", 0.55), _token("0", 0.39), _token(" 0", 0.05)]),
        _token(_SUFFIX),
    ]

    row = _attach(_PREFIX + "2" + _SUFFIX, tokens)["regions"][0]

    assert row["score_value"] == pytest.approx(1.1 / 0.94)
    assert row["score_source"] == "logprob_expected"


@pytest.mark.parametrize("score_probability, alternatives", [
    (0.45, [_token("1", 0.40)]),  # too little probability mass on valid scores
    (0.65, [_token("1", 0.40)]),  # the sum of two score probabilities exceeds one
    (None, [_token("1", 0.40)]),  # emitted score has no probability
    (0.40, [_token("1,", 0.55)]),  # punctuation-bearing alternatives supply no score mass
])
def test_untrustworthy_distribution_uses_discrete_score(score_probability, alternatives):
    tokens = [_token(_PREFIX), _token("2", score_probability, top=alternatives), _token(_SUFFIX)]

    row = _attach(_PREFIX + "2" + _SUFFIX, tokens)["regions"][0]

    assert row["score_value"] == 2.0
    assert row["score_source"] == "discrete"


@pytest.mark.parametrize("tokens", [
    [],
    [_token(_PREFIX), _token("2}", 0.45, top=[_token("3}", 0.50)]), _token("]}")],
    [_token(_PREFIX), _token("2", 0.45, top=[_token("3", 0.50)]), _token("}]")],
    [_token(_PREFIX), _token("2", 0.45, top=[_token("3", 0.50)], emitted=b"4"), _token(_SUFFIX)],
])
def test_score_token_requires_full_message_alignment_and_one_digit(tokens):
    row = _attach(_PREFIX + "2" + _SUFFIX, tokens)["regions"][0]

    assert row["score_value"] == 2.0
    assert row["score_source"] == "discrete"


def test_split_negative_zero_is_not_an_isolated_digit_score():
    tokens = [_token(_PREFIX + "-"), _token("0", 0.45, top=[_token("3", 0.50)]), _token(_SUFFIX)]

    row = _attach(_PREFIX + "-0" + _SUFFIX, tokens)["regions"][0]

    assert row["score_value"] == 0.0
    assert row["score_source"] == "discrete"


@pytest.mark.parametrize("option", [
    _token("\ud800", 0.55),
    {"token": "3", "logprob": -(10**500)},
])
def test_invalid_alternative_metadata_falls_back(option):
    tokens = [_token(_PREFIX), _token("2", 0.45, top=[option]), _token(_SUFFIX)]

    row = _attach(_PREFIX + "2" + _SUFFIX, tokens)["regions"][0]

    assert row["score_value"] == 2.0
    assert row["score_source"] == "discrete"


def test_unscored_region_preserves_null_and_input_is_unchanged():
    from src.pose_control.qwen21_semantic_rl.judge.logprob_score import attach_expected_scores

    text = '{"regions":[{"region_id":"hand_l","evaluable":false,"score":null}]}'
    parsed = json.loads(text)

    result = attach_expected_scores(text, [_token(text)], parsed)

    assert result["regions"][0]["score_value"] is None
    assert result["regions"][0]["score_source"] == "discrete"
    assert parsed == json.loads(text)
