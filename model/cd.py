"""MLflow side of the model pipeline (cd-model.yml): what to do next, and recording results.

    python -m model.cd next                          # action=..., version=..., production=...
    python -m model.cd needs-check                   # needed=true|false, version=...
    python -m model.cd record-check --version 7 --result health.json
    python -m model.cd record-shadow --version 7 --result shadow.json
    python -m model.cd record-promotion --version 7 --previous 3 --outcome promoted
    python -m model.cd reset --version 7             # test a version again
    python -m model.cd withdraw --version 7          # give up on the candidate on staging

Every result is a tag on the model version, plus Markdown for the job summary
(``--summary``, default stdout). The checks themselves run on the hosts
(``app.checks``); this module only talks to MLflow, so it runs on the CI runner.

The candidate's progress, as tags on its version:

    staging_check   passed | failed      health check after it reached staging
    shadow_test     passed | failed      shadow window evaluated
    promotion       promoted | rolled_back | rollback_failed
    withdrawn       <time>                given up by hand (model.cd withdraw)
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from mlflow import MlflowClient

from model.tracking import REGISTERED_MODEL
from model.validate import ACCEPTED, PRODUCTION, STAGING


@dataclass(frozen=True)
class Plan:
    action: str  # evaluate, promote or none
    version: str | None
    production: str | None
    reason: str
    # The offline review already accepted this candidate's KS difference from
    # production, so the shadow test shouldn't check the same difference again.
    skip_ks: bool = False

    def outputs(self) -> str:
        return (
            f"action={self.action}\nversion={self.version or ''}\n"
            f"production={self.production or ''}\nskip_ks={str(self.skip_ks).lower()}\n"
        )


DEFAULT_HOURS = 72


def now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")


def plan(
    client: MlflowClient,
    hours: int = DEFAULT_HOURS,
    at: pd.Timestamp | None = None,
    min_stat_hours: int = 0,
) -> Plan:
    """What the hourly run should do for the version staging points to.

    The shadow window is evaluated once ``hours`` (at least ``min_stat_hours``,
    the data the statistical checks need) have passed since the staging check,
    when recording started, so the hours before need no SSH at all. If the
    evaluation then finds too few recorded hours, it waits and the next hourly
    run tries again.
    """
    at = at if at is not None else pd.Timestamp.now(tz="UTC")
    hours = max(hours, min_stat_hours)
    aliases = client.get_registered_model(REGISTERED_MODEL).aliases
    version, production = aliases.get(STAGING), aliases.get(PRODUCTION)
    if version is None:
        return Plan("none", None, production, "No version has the staging alias.")
    if version == production:
        return Plan("none", version, production, f"Version {version} is already in production.")

    tags = client.get_model_version(REGISTERED_MODEL, version).tags
    check, shadow = tags.get("staging_check"), tags.get("shadow_test")
    if check is None:
        reason = f"Version {version} hasn't had its staging check (run cd-model: check-staging)."
        return Plan("none", version, production, reason)
    if check != "passed":
        reason = f"Version {version} failed its staging check; it won't be promoted."
        return Plan("none", version, production, reason)
    if shadow is None:
        checked_at = tags.get("staging_check_at")
        due = pd.Timestamp(checked_at) + pd.Timedelta(hours=hours) if checked_at else at
        if at < due:
            left = (due - at).total_seconds() / 3600
            reason = (
                f"Version {version}'s shadow test is running: {hours}-hour window, "
                f"about {left:.0f} hours left (due {due.isoformat()})."
            )
            return Plan("none", version, production, reason)
        skip_ks = tags.get("ks_test") == ACCEPTED
        reason = f"Evaluating version {version}'s shadow test."
        if skip_ks:
            reason += (
                " Its KS difference from production was accepted offline, so it's not checked."
            )
        return Plan("evaluate", version, production, reason, skip_ks)
    if shadow != "passed":
        reason = f"Version {version} failed its shadow test; it won't be promoted."
        return Plan("none", version, production, reason)
    if "promotion" not in tags:
        return Plan("promote", version, production, f"Promoting version {version}.")
    return Plan("none", version, production, f"Version {version}: promotion {tags['promotion']}.")


def set_tags(client: MlflowClient, version: str, tags: dict[str, str]) -> None:
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)


def load_result(path: Path) -> dict:
    """JSON from app.checks; a check that didn't run (no or bad output) counts as failed."""
    try:
        result = json.loads(path.read_text())
        if isinstance(result, dict) and "status" in result:
            return result
    except (OSError, ValueError):
        pass
    return {
        "status": "failed",
        "checks": [
            {"name": "run", "passed": False, "detail": "The check didn't run; see the step's log"}
        ],
    }


def check_table(checks: list[dict]) -> list[str]:
    lines = ["| Check | Result | Detail |", "|---|---|---|"]
    for c in checks:
        mark = "pass" if c["passed"] else "**fail**"
        lines.append(f"| {c['name']} | {mark} | {c['detail'].replace('|', '/')} |")
    return lines


def needs_check(client: MlflowClient) -> tuple[bool, str | None, str]:
    """Whether staging's version still needs its staging check: (needed, version, reason).

    ct-model succeeds without moving staging when its new version is queued
    behind a candidate mid shadow test (model.validate). Checking that
    candidate again would restart its shadow window, so only a version
    without a check result needs one.
    """
    aliases = client.get_registered_model(REGISTERED_MODEL).aliases
    version = aliases.get(STAGING)
    if version is None:
        return False, None, "No version has the staging alias."
    if version == aliases.get(PRODUCTION):
        return False, version, f"Version {version} is already in production."
    tags = client.get_model_version(REGISTERED_MODEL, version).tags
    if "staging_check" in tags:
        reason = (
            f"Version {version} already had its staging check ({tags['staging_check']}); "
            "staging didn't move, so it isn't checked again."
        )
        return False, version, reason
    return True, version, f"Checking version {version}."


def record_check(client: MlflowClient, version: str, result: dict) -> str:
    """Tag the staging health check's result; returns the summary."""
    status = result.get("status", "failed")
    failed = [c["name"] for c in result.get("checks", []) if not c["passed"]]
    tags = {"staging_check": status, "staging_check_at": now()}
    if failed:
        tags["staging_check_failed"] = ", ".join(failed)
    set_tags(client, version, tags)

    lines = [f"## Staging check: version {version} {status}", ""]
    lines.append(
        "Health check on the code in production. The shadow test is running on staging."
        if status == "passed"
        else "Version stays on staging but won't be promoted; production is unchanged."
    )
    return "\n".join([*lines, "", *check_table(result.get("checks", []))]) + "\n"


def record_shadow(client: MlflowClient, version: str, result: dict) -> str:
    """Tag the shadow test's result once decided; returns the summary."""
    status = result["status"]
    left_out = (
        f" {result['left_out']} more left out: the champion showed the host was in trouble"
        " those hours."
        if result.get("left_out")
        else ""
    )
    if result.get("superseded"):
        left_out += (
            f" {result['superseded']} more left out: scored against an earlier"
            " production model, before production moved."
        )
    if status == "waiting":
        return (
            f"## Shadow test: version {version} waiting\n\n"
            f"{result.get('records', 0)} of {result.get('hours', '?')} usable hours so far."
            f"{left_out}\n"
        )
    tags = {
        "shadow_test": status,
        "shadow_test_at": now(),
        "shadow_hours": str(result.get("records", 0)),
        "shadow_left_out_hours": str(result.get("left_out", 0)),
        "shadow_superseded_hours": str(result.get("superseded", 0)),
        "shadow_vs_production_version": str(result.get("champion") or ""),
    }
    for key in ("median_ms", "slowest_ms", "latency_ratio", "max_share", "agreement", "max_ks"):
        if key in result:
            tags[f"shadow_{key}"] = str(result[key])
    set_tags(client, version, tags)

    lines = [f"## Shadow test: version {version} {status}", ""]
    period = f"{result.get('first_hour')} to {result.get('last_hour')}"
    lines.append(
        f"{result.get('records', 0)} hours, {period}, "
        f"against {result.get('champion') or 'no production model'}.{left_out}"
    )
    lines.append(
        "Promoting to production next."
        if status == "passed"
        else "Blocked: production is unchanged."
    )
    return "\n".join([*lines, "", *check_table(result.get("checks", []))]) + "\n"


def record_promotion(
    client: MlflowClient, version: str, previous: str | None, outcome: str, detail: str = ""
) -> str:
    """Tag how the promotion ended; returns the summary."""
    set_tags(client, version, {"promotion": outcome, "promotion_at": now()})
    if outcome == "promoted":
        text = f"Production serves version {version} (was {previous or 'none'})."
    elif outcome == "rolled_back":
        text = (
            f"Production didn't report version {version} in time, so the alias moved back to "
            f"version {previous} and production reloaded it."
        )
    else:
        text = f"Production didn't report version {version}, and rolling back failed."
    lines = [f"## Promotion: {outcome.replace('_', ' ')}", "", text]
    if detail:
        lines += ["", detail]
    return "\n".join(lines) + "\n"


PIPELINE_TAGS = ("staging_check", "shadow_", "promotion", "withdrawn")


def reset(client: MlflowClient, version: str) -> list[str]:
    """Forget a version's staging check, shadow test and promotion, to test it again.

    Removes only the tags this pipeline writes (``PIPELINE_TAGS`` prefixes);
    the evaluation gate and KS test tags stay. Returns the tags removed. The
    shadow test also remembers decided versions in Redis on the ops instance;
    see docs/ops/retraining.md for clearing that.
    """
    tags = client.get_model_version(REGISTERED_MODEL, version).tags
    removed = sorted(k for k in tags if k.startswith(PIPELINE_TAGS))
    for key in removed:
        client.delete_model_version_tag(REGISTERED_MODEL, version, key)
    return removed


def withdraw(client: MlflowClient, version: str, at: str | None = None) -> str:
    """Give up on the candidate on staging, so the next retrain takes its place.

    A candidate on staging that isn't decided yet makes later retrains queue
    behind it (model.validate). Withdrawing tags it ``withdrawn`` and points
    staging back at production: with staging = production there's no
    undecided candidate, and the hourly run does nothing until the next
    version passes validation. Returns the summary.
    """
    aliases = client.get_registered_model(REGISTERED_MODEL).aliases
    staging, production = aliases.get(STAGING), aliases.get(PRODUCTION)
    if staging != version:
        raise ValueError(f"staging is version {staging}, not {version}; nothing changed")
    if production is None:
        raise ValueError("no production version to point staging at; nothing changed")
    if staging == production:
        raise ValueError(f"version {version} is in production; nothing to withdraw")
    client.set_model_version_tag(REGISTERED_MODEL, version, "withdrawn", at or now())
    client.set_registered_model_alias(REGISTERED_MODEL, STAGING, production)
    return (
        f"## Withdrew version {version}\n\n`staging` now points to production's version "
        f"**{production}**; the next version that passes validation becomes the candidate. "
        "Staging keeps serving version "
        f"{version} until then.\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, help="append Markdown here (default: stdout)")
    commands = parser.add_subparsers(dest="command", required=True)
    next_cmd = commands.add_parser("next", help="print the hourly run's plan as key=value lines")
    next_cmd.add_argument("--hours", type=int, default=DEFAULT_HOURS, help="shadow window")
    next_cmd.add_argument(
        "--min-stat-hours", type=int, default=0, help="hours the statistical checks need"
    )
    next_cmd.add_argument("--output", type=Path, help="append key=value lines here")
    needs_cmd = commands.add_parser("needs-check", help="does staging's version need its check?")
    needs_cmd.add_argument("--output", type=Path, help="append key=value lines here")
    for name in ("record-check", "record-shadow"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--version", required=True)
        cmd.add_argument("--result", type=Path, required=True, help="JSON from app.checks")
        cmd.add_argument("--status-output", type=Path, help="append status=<status> here")
    promotion_cmd = commands.add_parser("record-promotion")
    promotion_cmd.add_argument("--version", required=True)
    promotion_cmd.add_argument("--previous", default="")
    promotion_cmd.add_argument(
        "--outcome", required=True, choices=["promoted", "rolled_back", "rollback_failed"]
    )
    promotion_cmd.add_argument("--detail", default="")
    reset_cmd = commands.add_parser("reset", help="forget a version's pipeline results")
    reset_cmd.add_argument("--version", required=True)
    withdraw_cmd = commands.add_parser("withdraw", help="give up on the candidate on staging")
    withdraw_cmd.add_argument("--version", required=True)
    args = parser.parse_args(argv)

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        print(
            "Set MLFLOW_TRACKING_URI (and the pipeline login) first; "
            "see docs/ops/retraining.md, 'Promoting or rolling back by hand'",
            file=sys.stderr,
        )
        return 2
    client = MlflowClient()
    if args.command == "next":
        result = plan(client, args.hours, min_stat_hours=args.min_stat_hours)
        if args.output:
            with args.output.open("a") as out:
                out.write(result.outputs())
        else:
            print(result.outputs(), end="")
        summary = f"## Model pipeline\n\n{result.reason}\n"
    elif args.command == "needs-check":
        needed, version, reason = needs_check(client)
        lines = f"needed={str(needed).lower()}\nversion={version or ''}\n"
        if args.output:
            with args.output.open("a") as out:
                out.write(lines)
        else:
            print(lines, end="")
        summary = f"## Staging check\n\n{reason}\n"
    elif args.command in ("record-check", "record-shadow"):
        checked = load_result(args.result)
        record = record_check if args.command == "record-check" else record_shadow
        summary = record(client, args.version, checked)
        if args.status_output:
            with args.status_output.open("a") as out:
                out.write(f"status={checked['status']}\n")
    elif args.command == "withdraw":
        try:
            summary = withdraw(client, args.version)
        except ValueError as err:
            print(f"Version {args.version}: {err}", file=sys.stderr)
            return 1
    elif args.command == "reset":
        removed = reset(client, args.version)
        summary = f"Version {args.version}: removed {', '.join(removed) or 'no tags'}.\n"
    else:
        summary = record_promotion(
            client, args.version, args.previous or None, args.outcome, args.detail
        )

    if args.summary:
        with args.summary.open("a") as out:
            out.write(summary)
    else:
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
