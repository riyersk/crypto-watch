"""Append-only raw data archive with point-in-time reads.

Layout (Hive-style partitions, readable by pandas, PyArrow, DuckDB and Athena):

    <root>/source=<source>/granularity=<granularity>/coin=<coin>/date=<YYYY-MM-DD>/data.parquet

Each row has ``timestamp`` (the time the value describes), ``price``, ``volume``
and ``received_at`` (when we fetched it), all times in UTC. When a value changes
between fetches (for example the still-forming latest point), the new value is
kept as another revision instead of overwriting the old one, so a read can
reconstruct exactly what was known at any past moment.
"""

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

COLUMNS = ["timestamp", "price", "volume", "received_at"]
PARTITION_FILE = "data.parquet"
# Reads always return times at this resolution. Partitions written at
# different times can come back as ns or us, and the same as_of read must
# return an identical frame.
TIME_DTYPE = "datetime64[us, UTC]"


@dataclass(frozen=True)
class RawSeries:
    """One raw time series, e.g. hourly bitcoin prices from CoinGecko."""

    source: str
    granularity: str
    coin: str

    def directory(self, root: Path) -> Path:
        return (
            root / f"source={self.source}" / f"granularity={self.granularity}" / f"coin={self.coin}"
        )

    def partition(self, root: Path, day: date) -> Path:
        return self.directory(root) / f"date={day.isoformat()}" / PARTITION_FILE


def empty() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype=TIME_DTYPE),
            "price": pd.Series(dtype=float),
            "volume": pd.Series(dtype=float),
            "received_at": pd.Series(dtype=TIME_DTYPE),
        }
    )


def merge_revisions(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Combine rows, keeping every distinct value each timestamp has had.

    A row that repeats the previous revision of the same timestamp (same price
    and volume) adds nothing and is dropped, so the earliest ``received_at`` for
    an unchanged value is kept.
    """
    rows = pd.concat([existing, new], ignore_index=True)[COLUMNS]
    rows = rows.sort_values(["timestamp", "received_at"], kind="stable").reset_index(drop=True)
    previous = rows.shift()
    repeat = (
        rows.timestamp.eq(previous.timestamp)
        & rows.price.eq(previous.price)
        & rows.volume.eq(previous.volume)
    )
    return rows[~repeat].reset_index(drop=True)


def write_raw(rows: pd.DataFrame, root: Path, series: RawSeries) -> list[Path]:
    """Merge rows (with COLUMNS) into one file per UTC date of ``timestamp``.

    Files are written to a temporary name and then renamed, so a crash can't
    leave a half-written partition.
    """
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"rows are missing columns: {sorted(missing)}")

    written = []
    for day, new in rows.groupby(rows.timestamp.dt.date):
        path = series.partition(root, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = pd.read_parquet(path) if path.exists() else empty()
        merged = merge_revisions(existing, new)
        tmp = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        written.append(path)
    return written


def read_raw(
    root: Path,
    series: RawSeries,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Latest known value per timestamp, optionally as known at ``as_of``.

    ``start`` and ``end`` bound ``timestamp`` (inclusive). Returns COLUMNS
    sorted by timestamp, one row per timestamp.
    """
    files = sorted(series.directory(root).glob(f"date=*/{PARTITION_FILE}"))
    if start is not None:
        files = [f for f in files if _partition_date(f) >= start.date()]
    if end is not None:
        files = [f for f in files if _partition_date(f) <= end.date()]
    if not files:
        return empty()

    rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if as_of is not None:
        rows = rows[rows.received_at <= as_of]
    if start is not None:
        rows = rows[rows.timestamp >= start]
    if end is not None:
        rows = rows[rows.timestamp <= end]
    return (
        rows.sort_values(["timestamp", "received_at"], kind="stable")
        .drop_duplicates(subset="timestamp", keep="last")
        .reset_index(drop=True)[COLUMNS]
        .astype({"timestamp": TIME_DTYPE, "received_at": TIME_DTYPE})
    )


def _partition_date(path: Path) -> date:
    return date.fromisoformat(path.parent.name.removeprefix("date="))
