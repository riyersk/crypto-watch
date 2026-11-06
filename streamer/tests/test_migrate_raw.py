import os

import pandas as pd
import pytest

from streamer import migrate_raw
from streamer.raw import RawSeries, read_raw

MTIME = pd.Timestamp("2026-11-05T15:42:00Z")


def old_file(path, times: list[str], price: float = 100.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, utc=True),
            "price": [price] * len(times),
            "volume": [10.0] * len(times),
        }
    ).to_parquet(path, index=False)
    os.utime(path, (MTIME.timestamp(), MTIME.timestamp()))
    return path


def test_old_archive_files_move_into_the_raw_layout(tmp_path):
    old = tmp_path / "archive"
    five_min_times = ["2026-11-05T10:00", "2026-11-05T10:05"]
    old_file(old / "5min" / "bitcoin" / "2026-11-05.parquet", five_min_times)
    old_file(old / "1h" / "bitcoin" / "2026-11-04.parquet", ["2026-11-04T10:00"])
    root = tmp_path / "raw"

    counts = migrate_raw.main(["--root", str(root), "--old-archive", str(old)])

    assert counts == {"archive": 3}
    five_min = read_raw(root, RawSeries("coingecko", "5min", "bitcoin"))
    hourly = read_raw(root, RawSeries("coingecko", "1h", "bitcoin"))
    assert len(five_min) == 2 and len(hourly) == 1
    assert (five_min.received_at == MTIME).all()  # file time stands in for fetch time


def test_backfill_uses_the_given_received_at(tmp_path):
    backfill = old_file(tmp_path / "backfill.parquet", ["2026-08-13T00:00", "2026-08-13T01:00"])
    root = tmp_path / "raw"

    received = ["--backfill-received-at", "2026-11-04T18:40:00Z"]
    counts = migrate_raw.main(["--root", str(root), "--backfill", str(backfill), *received])

    assert counts == {"backfill": 2}
    data = read_raw(root, RawSeries("coingecko", "1h", "bitcoin"))
    assert (data.received_at == pd.Timestamp("2026-11-04T18:40:00Z")).all()


def test_backfill_defaults_to_file_time(tmp_path):
    backfill = old_file(tmp_path / "backfill.parquet", ["2026-08-13T00:00"])
    root = tmp_path / "raw"

    migrate_raw.main(["--root", str(root), "--backfill", str(backfill)])

    data = read_raw(root, RawSeries("coingecko", "1h", "bitcoin"))
    assert data.received_at.iloc[0] == MTIME


def test_backfill_received_at_requires_a_timezone(tmp_path):
    naive = ["--backfill-received-at", "2026-11-04"]  # no timezone
    args = ["--root", str(tmp_path), "--backfill", "x.parquet", *naive]

    with pytest.raises(SystemExit):
        migrate_raw.main(args)


def test_migrating_twice_adds_nothing(tmp_path):
    old = tmp_path / "archive"
    old_file(old / "1h" / "bitcoin" / "2026-11-04.parquet", ["2026-11-04T10:00"])
    root = tmp_path / "raw"

    migrate_raw.main(["--root", str(root), "--old-archive", str(old)])
    migrate_raw.main(["--root", str(root), "--old-archive", str(old)])

    day = pd.Timestamp("2026-11-04").date()
    partition = RawSeries("coingecko", "1h", "bitcoin").partition(root, day)
    assert len(pd.read_parquet(partition)) == 1
