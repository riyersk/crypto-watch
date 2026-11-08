"""One-time migration of earlier archive files and the 90-day backfill into the raw layout.

Earlier files have no ``received_at``. Each file's last-modified time is used
instead: it can be later than when a row was really fetched, but never
earlier, so point-in-time reads never see data before it was available.

Usage (on the ops instance):
    python -m streamer.migrate_raw --old-archive /var/lib/crypto-watch/archive \\
        --backfill /tmp/bitcoin_hourly_90d.parquet --backfill-received-at 2026-11-04T18:40:00Z \\
        --root /var/lib/crypto-watch/raw
"""

import argparse
from pathlib import Path

import pandas as pd

from streamer.archive import SOURCE
from streamer.raw import RawSeries, write_raw

BACKFILL_GRANULARITY = "1h"


def modified_at(path: Path) -> pd.Timestamp:
    return pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")


def migrate_file(path: Path, root: Path, series: RawSeries, received_at: pd.Timestamp) -> int:
    rows = pd.read_parquet(path)[["timestamp", "price", "volume"]].assign(received_at=received_at)
    write_raw(rows, root, series)
    return len(rows)


def migrate_archive(old_archive: Path, root: Path, coin: str) -> int:
    """Migrate ``<old_archive>/<granularity>/<coin>/<date>.parquet`` files."""
    total = 0
    for path in sorted(old_archive.glob(f"*/{coin}/*.parquet")):
        granularity = path.parent.parent.name
        total += migrate_file(path, root, RawSeries(SOURCE, granularity, coin), modified_at(path))
    return total


def main(argv: list[str] | None = None) -> dict[str, int]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="raw archive root")
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--old-archive", type=Path, help="earlier <granularity>/<coin>/ layout")
    parser.add_argument("--backfill", type=Path, help="hourly backfill Parquet file")
    parser.add_argument(
        "--backfill-received-at",
        type=lambda value: pd.Timestamp(value).tz_convert("UTC"),
        help="when the backfill was fetched (ISO 8601 with timezone); default: file time",
    )
    args = parser.parse_args(argv)

    counts = {}
    if args.old_archive:
        counts["archive"] = migrate_archive(args.old_archive, args.root, args.coin)
    if args.backfill:
        received_at = args.backfill_received_at or modified_at(args.backfill)
        series = RawSeries(SOURCE, BACKFILL_GRANULARITY, args.coin)
        counts["backfill"] = migrate_file(args.backfill, args.root, series, received_at)
    print(f"Migrated rows: {counts}")
    return counts


if __name__ == "__main__":
    main()
