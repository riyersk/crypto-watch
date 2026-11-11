import json

import pytest

from model import ks_noise
from model.labels import REGIMES
from model.tests.test_train import FAST, make_bars


@pytest.fixture(scope="module")
def measured():
    return ks_noise.measure(make_bars(), [1, 2, 3], hours=48, config=FAST)


def test_every_pair_of_seeds_is_compared(measured):
    assert [p["seeds"] for p in measured["pairs"]] == [[1, 2], [1, 3], [2, 3]]
    for pair in measured["pairs"]:
        assert set(pair["ks"]) == set(REGIMES)
        assert all(0.0 <= v <= 1.0 for v in pair["ks"].values())
        assert pair["max_ks"] == max(pair["ks"].values())
        assert pair["macro_f1_difference"] >= 0.0
        assert 0.0 <= pair["agreement"] <= 1.0
    assert measured["hours_scored"] == 48


def test_spreads_summarize_the_pairs(measured):
    largest = max(p["max_ks"] for p in measured["pairs"])
    assert measured["max_ks"]["max"] == pytest.approx(largest)
    for regime in REGIMES:
        values = [p["ks"][regime] for p in measured["pairs"]]
        assert measured["ks"][regime]["max"] == pytest.approx(max(values))
    f1 = measured["test_macro_f1"]
    assert measured["macro_f1_difference"]["max"] == pytest.approx(
        max(f1.values()) - min(f1.values())
    )


def test_the_same_seed_gives_identical_models():
    same = ks_noise.measure(make_bars(), [7, 7], hours=48, config=FAST)

    [pair] = same["pairs"]
    assert pair["max_ks"] == 0.0
    assert pair["macro_f1_difference"] == 0.0


def test_suggestions_add_the_margin_and_round_up(measured):
    largest = measured["max_ks"]["max"]
    suggested = measured["suggested"]["ks_threshold"]
    assert largest + ks_noise.KS_MARGIN <= suggested < largest + 2 * ks_noise.KS_MARGIN + 1e-9
    assert suggested == ks_noise.round_up(suggested, ks_noise.KS_MARGIN)
    assert measured["suggested"]["macro_f1_margin"] >= measured["macro_f1_difference"]["max"]


def test_identical_models_always_agree():
    same = ks_noise.measure(make_bars(), [7, 7], hours=48, config=FAST)

    assert same["pairs"][0]["agreement"] == 1.0


def test_min_agreement_allows_for_a_24_hour_sample():
    # 0.9 less two standard errors of 24 hours (0.12): 0.78, rounded down to 0.75.
    assert ks_noise.min_agreement(0.9, scored=168) == 0.75
    assert ks_noise.min_agreement(0.5, scored=168) == 0.25
    assert ks_noise.min_agreement(0.05, scored=168) == 0.0


def test_perfect_agreement_still_leaves_room_for_chance():
    # Never disagreeing in 168 hours bounds disagreement near 3/168, not at 0.
    assert ks_noise.min_agreement(1.0, scored=168) == 0.9


def test_round_up():
    assert ks_noise.round_up(0.31, 0.05) == 0.35
    assert ks_noise.round_up(0.35, 0.05) == 0.35
    assert ks_noise.round_up(0.021, 0.01) == 0.03


def test_the_result_is_json(measured):
    json.dumps(measured)


def test_report_lists_each_regime_and_the_suggestion(measured):
    text = ks_noise.report(measured)

    for regime in REGIMES:
        assert f"KS {regime}" in text
    assert "Suggested KS threshold" in text
