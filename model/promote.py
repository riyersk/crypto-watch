"""Move the production alias: promote the staging version, or roll back.

    uv run python -m model.promote               # production -> the version staging points to
    uv run python -m model.promote --version 3   # production -> version 3 (e.g. a rollback)

Connection settings come from MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME
and MLFLOW_TRACKING_PASSWORD (see docs/ops/retraining.md).
"""

import argparse
import sys

import pandas as pd
from mlflow import MlflowClient

from model.tracking import REGISTERED_MODEL
from model.validate import PRODUCTION, STAGING


def promote(client: MlflowClient, version: str | None = None) -> tuple[str | None, str]:
    """Point production at ``version`` (default: staging's). Returns (previous, new)."""
    aliases = client.get_registered_model(REGISTERED_MODEL).aliases
    target = version or aliases.get(STAGING)
    if target is None:
        raise ValueError("Nothing to promote: no version given and no staging alias")
    client.get_model_version(REGISTERED_MODEL, target)  # fails clearly if it doesn't exist
    previous = aliases.get(PRODUCTION)
    client.set_registered_model_alias(REGISTERED_MODEL, PRODUCTION, target)
    now = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    client.set_model_version_tag(REGISTERED_MODEL, target, "promoted_to_production_at", now)
    return previous, target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", help="version to serve (default: the staging version)")
    args = parser.parse_args(argv)

    try:
        previous, target = promote(MlflowClient(), args.version)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    if previous == target:
        print(f"production already points to version {target}")
    else:
        print(f"production: version {previous or '(none)'} -> version {target}")
        if previous:
            print(f"To roll back: uv run python -m model.promote --version {previous}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
