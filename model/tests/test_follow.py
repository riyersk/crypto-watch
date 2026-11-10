import fakeredis
import numpy as np
import pandas as pd
import pytest

from app import follow as store
from app.follow import FollowState
from app.predictions import PredictionRecord
from app.shadow import ModelScore
from model import follow
from model.labels import REGIMES

START = pd.Timestamp("2026-11-09T01:00Z")
H = pd.Timedelta(hours=1)
FEE = 0.001


def at(hours: int) -> pd.Timestamp:
    return START + hours * H


def predicted(bar_time, regime: str | None) -> PredictionRecord:
    if regime is None:
        score = ModelScore("crypto-watch-regime/3", "sha256:x", error="boom")
    else:
        probs = {r: (0.8 if r == regime else 0.1) for r in REGIMES}
        score = ModelScore("crypto-watch-regime/3", "sha256:x", probs, 1.0)
    return PredictionRecord(bar_time, bar_time + pd.Timedelta("1min"), score)


def prices(*values: float, start: pd.Timestamp = START) -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="h"))


def test_nothing_until_production_logs_a_prediction():
    assert follow.advance(None, [], prices(100, 101)) is None


def test_starts_in_cash_at_the_first_prediction():
    state = follow.advance(None, [predicted(at(0), "flat")], prices(100, 110, 120))

    assert (state.start, state.through) == (START, at(2))
    assert (state.value, state.holding, state.checks, state.trades) == (1.0, False, 1, 0)


def test_bullish_buys_and_the_value_follows_the_price():
    state = follow.advance(None, [predicted(at(0), "bullish")], prices(100, 110, 99))

    assert state.holding is True
    assert state.trades == 1
    assert state.value == pytest.approx((1 - FEE) * 99 / 100)
    assert state.change == pytest.approx((1 - FEE) * 0.99 - 1)


def test_only_every_sixth_hour_is_a_check():
    records = [
        predicted(at(0), "bullish"),
        predicted(at(1), "bearish"),  # between checks: ignored
        predicted(at(6), "bearish"),  # a check: sells
    ]
    close = prices(*[100 + h for h in range(10)])  # 100 .. 109

    state = follow.advance(None, records, close)

    assert (state.checks, state.trades, state.holding) == (2, 2, False)
    assert state.value == pytest.approx((1 - FEE) ** 2 * 106 / 100)


def test_flat_and_missing_or_failed_hours_keep_the_position():
    records = [predicted(at(0), "bullish"), predicted(at(6), "flat"), predicted(at(18), None)]
    close = prices(*[100 + h for h in range(25)])  # nothing logged at hour 12

    state = follow.advance(None, records, close)

    assert (state.checks, state.trades, state.holding) == (4, 1, True)
    assert state.value == pytest.approx((1 - FEE) * 124 / 100)


def test_hourly_runs_match_one_run_over_everything():
    rng = np.random.default_rng(0)
    close = prices(*(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60)))))
    records = [predicted(at(h), REGIMES[rng.integers(3)]) for h in range(60)]

    once = follow.advance(None, records, close)
    state = None
    for hours in range(1, 61):
        state = follow.advance(state, records, close.iloc[:hours])

    assert state.to_json() == once.to_json()


def test_a_price_gap_carries_the_last_price_forward():
    close = prices(100, np.nan, np.nan, 90)

    state = follow.advance(None, [predicted(at(0), "bullish")], close)

    assert state.through == at(3)
    assert state.value == pytest.approx((1 - FEE) * 0.9)


def test_waits_for_a_price_at_the_start():
    state = follow.advance(None, [predicted(at(0), "bullish")], prices(100, start=at(-1)))

    assert (state.through, state.value, state.checks) == (START, 1.0, 0)


def test_trimmed_predictions_dont_restart_the_total():
    close = prices(*[100 + h for h in range(13)])
    first = follow.advance(None, [predicted(at(0), "bullish")], close.iloc[:7])

    # The log has since dropped hour 0; the stored total still starts there.
    later = follow.advance(first, [predicted(at(6), "flat")], close)

    assert later.start == START
    assert later.value == pytest.approx((1 - FEE) * 112 / 100)


def test_the_total_round_trips_through_redis():
    client = fakeredis.FakeRedis()
    state = FollowState(START, at(5), 1.02, True, 1, 1)

    assert store.read(client, "bitcoin") is None
    store.write(client, "bitcoin", state)
    assert store.read(client, "bitcoin") == state
