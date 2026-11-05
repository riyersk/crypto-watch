import pandas as pd

from streamer import archive
from streamer.coingecko import API_KEY_ENV, market_chart_to_frame
from streamer.tests.fakes import market_chart_payload

FIVE_MIN_MS = 300_000
# 23:50 UTC, so a few points spill over into the next UTC date.
T0 = int(pd.Timestamp("2026-01-01T23:50:00Z").timestamp() * 1000)


def frame(start_ms: int, count: int, price_offset: float = 0.0) -> pd.DataFrame:
    points = [(start_ms + i * FIVE_MIN_MS, 100.0 + i + price_offset, 10.0) for i in range(count)]
    return market_chart_to_frame(market_chart_payload(points))


def test_rows_are_split_into_one_file_per_utc_date(tmp_path):
    paths = archive.write_daily_partitions(frame(T0, 4), tmp_path)

    assert [p.name for p in paths] == ["2026-01-01.parquet", "2026-01-02.parquet"]
    assert len(pd.read_parquet(paths[0])) == 2  # 23:50, 23:55
    assert len(pd.read_parquet(paths[1])) == 2  # 00:00, 00:05


def test_overlapping_runs_merge_without_duplicates(tmp_path):
    archive.write_daily_partitions(frame(T0, 4), tmp_path)
    # Second run overlaps the last two points and adds two new ones.
    archive.write_daily_partitions(frame(T0 + 2 * FIVE_MIN_MS, 4, price_offset=0.5), tmp_path)

    day2 = pd.read_parquet(tmp_path / "2026-01-02.parquet")
    assert len(day2) == 4  # 00:00, 00:05, 00:10, 00:15
    assert day2.timestamp.is_monotonic_increasing
    assert not day2.timestamp.duplicated().any()
    assert day2.price.iloc[0] == 100.5  # overlapping row takes the newer value


def test_no_temporary_files_are_left_behind(tmp_path):
    archive.write_daily_partitions(frame(T0, 4), tmp_path)

    assert list(tmp_path.glob("*.tmp")) == []


def fake_fetcher(calls: list):
    def fake_fetch(coin, days, api_key):
        calls.append((coin, days, api_key))
        return market_chart_payload([(T0, 100.0, 10.0), (T0 + FIVE_MIN_MS, 101.0, 11.0)])

    return fake_fetch


def test_main_archives_every_granularity_under_its_own_directory(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    calls = []
    monkeypatch.setattr(archive, "fetch_market_chart", fake_fetcher(calls))

    paths = archive.main(["--coin", "bitcoin", "--archive-dir", str(tmp_path)])

    # 1 day of history returns 5-minute points; 2 days returns hourly points.
    assert sorted(calls) == [("bitcoin", 1, "test-key"), ("bitcoin", 2, "test-key")]
    assert paths == {
        "5min": [tmp_path / "5min" / "bitcoin" / "2026-01-01.parquet"],
        "1h": [tmp_path / "1h" / "bitcoin" / "2026-01-01.parquet"],
    }


def test_main_can_archive_a_single_granularity(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    calls = []
    monkeypatch.setattr(archive, "fetch_market_chart", fake_fetcher(calls))

    paths = archive.main(["--archive-dir", str(tmp_path), "--granularity", "1h"])

    assert calls == [("bitcoin", 2, "test-key")]
    assert list(paths) == ["1h"]
