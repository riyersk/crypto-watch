import pandas as pd
import pytest

from streamer.raw import COLUMNS, RawSeries, read_raw, write_raw

SERIES = RawSeries(source="coingecko", granularity="1h", coin="bitcoin")


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def rows(points: list[tuple[str, float, str]]) -> pd.DataFrame:
    """(timestamp, price, received_at) -> raw rows; volume = price * 10."""
    return pd.DataFrame(
        {
            "timestamp": [ts(t) for t, _, _ in points],
            "price": [p for _, p, _ in points],
            "volume": [p * 10 for _, p, _ in points],
            "received_at": [ts(r) for _, _, r in points],
        }
    )


def stored(root, day: str) -> pd.DataFrame:
    return pd.read_parquet(SERIES.partition(root, pd.Timestamp(day).date()))


def test_partition_path_uses_hive_style_layout(tmp_path):
    path = SERIES.partition(tmp_path, pd.Timestamp("2026-11-05").date())

    assert path == (
        tmp_path
        / "source=coingecko"
        / "granularity=1h"
        / "coin=bitcoin"
        / "date=2026-11-05"
        / "data.parquet"
    )


def test_rows_are_split_by_utc_date(tmp_path):
    points = [
        ("2026-11-04T23:00", 100, "2026-11-05T01:00"),
        ("2026-11-05T00:00", 101, "2026-11-05T01:00"),
    ]

    written = write_raw(rows(points), tmp_path, SERIES)

    assert [p.parent.name for p in written] == ["date=2026-11-04", "date=2026-11-05"]
    assert list(stored(tmp_path, "2026-11-05").columns) == COLUMNS


def test_repeated_values_keep_the_first_time_they_were_seen(tmp_path):
    write_raw(rows([("2026-11-05T10:00", 100, "2026-11-05T10:05")]), tmp_path, SERIES)
    write_raw(rows([("2026-11-05T10:00", 100, "2026-11-05T22:05")]), tmp_path, SERIES)

    data = stored(tmp_path, "2026-11-05")
    assert len(data) == 1
    assert data.received_at.iloc[0] == ts("2026-11-05T10:05")


def test_changed_values_are_kept_as_revisions(tmp_path):
    write_raw(rows([("2026-11-05T10:00", 100, "2026-11-05T10:05")]), tmp_path, SERIES)
    write_raw(rows([("2026-11-05T10:00", 101, "2026-11-05T11:05")]), tmp_path, SERIES)

    assert stored(tmp_path, "2026-11-05").price.tolist() == [100, 101]


def test_a_value_that_changes_back_is_a_new_revision(tmp_path):
    for price, received in [(100, "10:05"), (101, "11:05"), (100, "12:05")]:
        write_raw(rows([("2026-11-05T10:00", price, f"2026-11-05T{received}")]), tmp_path, SERIES)

    assert stored(tmp_path, "2026-11-05").price.tolist() == [100, 101, 100]


def test_read_returns_the_latest_revision_per_timestamp(tmp_path):
    write_raw(
        rows(
            [
                ("2026-11-05T10:00", 100, "2026-11-05T10:05"),
                ("2026-11-05T10:00", 101, "2026-11-05T11:05"),
                ("2026-11-05T11:00", 105, "2026-11-05T11:05"),
            ]
        ),
        tmp_path,
        SERIES,
    )

    data = read_raw(tmp_path, SERIES)

    assert data.price.tolist() == [101, 105]
    assert list(data.columns) == COLUMNS


def test_read_as_of_reproduces_what_was_known_then(tmp_path):
    write_raw(
        rows(
            [
                ("2026-11-05T10:00", 100, "2026-11-05T10:05"),
                ("2026-11-05T10:00", 101, "2026-11-05T11:05"),  # revised later
                ("2026-11-05T11:00", 105, "2026-11-05T11:05"),  # not known yet at 10:30
            ]
        ),
        tmp_path,
        SERIES,
    )

    data = read_raw(tmp_path, SERIES, as_of=ts("2026-11-05T10:30"))

    assert data.price.tolist() == [100]


def test_read_filters_by_time_range(tmp_path):
    write_raw(
        rows(
            [
                ("2026-11-03T12:00", 90, "2026-11-06T00:00"),
                ("2026-11-04T12:00", 95, "2026-11-06T00:00"),
                ("2026-11-05T12:00", 100, "2026-11-06T00:00"),
            ]
        ),
        tmp_path,
        SERIES,
    )

    data = read_raw(tmp_path, SERIES, start=ts("2026-11-04T00:00"), end=ts("2026-11-04T23:59"))

    assert data.price.tolist() == [95]


def test_reading_a_missing_series_returns_no_rows(tmp_path):
    data = read_raw(tmp_path, SERIES)

    assert data.empty
    assert list(data.columns) == COLUMNS


def test_rows_without_received_at_are_rejected(tmp_path):
    without = rows([("2026-11-05T10:00", 100, "2026-11-05T10:05")]).drop(columns="received_at")

    with pytest.raises(ValueError, match="received_at"):
        write_raw(without, tmp_path, SERIES)


def test_no_temporary_files_are_left_behind(tmp_path):
    write_raw(rows([("2026-11-05T10:00", 100, "2026-11-05T10:05")]), tmp_path, SERIES)

    assert list(tmp_path.rglob("*.tmp")) == []


def test_reads_return_one_time_resolution_whatever_was_written(tmp_path):
    coarse = rows([("2026-11-05T10:00", 100, "2026-11-05T10:05")])
    fine = rows([("2026-11-05T11:00", 101, "2026-11-05T11:05")])
    write_raw(coarse.astype({"timestamp": "datetime64[s, UTC]"}), tmp_path, SERIES)
    write_raw(fine.astype({"timestamp": "datetime64[ns, UTC]"}), tmp_path, SERIES)

    data = read_raw(tmp_path, SERIES)

    assert str(data.timestamp.dtype) == "datetime64[us, UTC]"
    assert str(data.received_at.dtype) == "datetime64[us, UTC]"
    assert read_raw(tmp_path / "empty", SERIES).timestamp.dtype == data.timestamp.dtype
