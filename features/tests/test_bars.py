import math

import pandas as pd

from features.bars import MAX_FILLED_BARS, to_hourly_bars


def raw(rows: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime([t for t, _ in rows], utc=True),
            "price": [p for _, p in rows],
            "volume": [p * 10 for _, p in rows],
        }
    )


def test_bars_are_labeled_by_close_and_take_last_observation():
    bars = to_hourly_bars(
        raw(
            [
                ("2026-01-01T00:20", 100.0),
                ("2026-01-01T00:50", 101.0),  # last in (00:00, 01:00] -> bar 01:00
                ("2026-01-01T01:30", 102.0),
                ("2026-01-01T02:00", 103.0),  # exactly on the hour closes bar 02:00
            ]
        )
    )

    expected = pd.to_datetime(["2026-01-01T01:00", "2026-01-01T02:00"], utc=True)
    assert list(bars.index) == list(expected)
    assert list(bars.price) == [101.0, 103.0]


def test_incomplete_last_bar_is_dropped():
    bars = to_hourly_bars(
        raw([("2026-01-01T00:30", 100.0), ("2026-01-01T01:30", 101.0)]),
        as_of=pd.Timestamp("2026-01-01T01:45", tz="UTC"),
    )

    # Bar 02:00 covers (01:00, 02:00] and hasn't closed by 01:45.
    assert list(bars.index) == [pd.Timestamp("2026-01-01T01:00", tz="UTC")]


def test_short_gaps_are_filled_and_long_gaps_are_not():
    rows = [("2026-01-01T00:30", 100.0)]
    # Nothing for the next several hours, then data resumes.
    rows.append(("2026-01-01T06:30", 106.0))
    # as_of 07:00 so the bar holding the 06:30 observation has closed.
    bars = to_hourly_bars(raw(rows), as_of=pd.Timestamp("2026-01-01T07:00", tz="UTC"))

    filled = bars.price.iloc[1 : 1 + MAX_FILLED_BARS]
    assert list(filled) == [100.0] * MAX_FILLED_BARS
    assert math.isnan(bars.price.iloc[1 + MAX_FILLED_BARS])
    assert bars.price.iloc[-1] == 106.0


def test_empty_input_returns_empty_bars():
    bars = to_hourly_bars(raw([]))

    assert bars.empty
    assert list(bars.columns) == ["price", "volume"]
