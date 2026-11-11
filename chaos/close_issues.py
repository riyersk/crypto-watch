"""Close chaos issues that a passing run shows are fixed.

A failed chaos run opens an issue (chaos.yml): "Chaos suite failed on staging
(<branch>, <date>)", with the results table. When a later run on the same
branch passes, the fix worked, but nothing closed the issue. This closes each
open one whose failed scenarios all passed in this run, with a comment
linking it. An issue with a scenario this run didn't include stays open: a
by-hand run of one scenario can't vouch for another.

    python3 -m chaos.close_issues --ref release/v1.5.0 --run-url <url> results/*/summary.md

Uses the gh CLI (GH_TOKEN). Standard library only, like chaos.run.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

LABEL = "area: chaos"
TITLE = "Chaos suite failed on staging ({ref}, "
ROW = re.compile(r"^\| ([a-z0-9-]+) \| (pass|\*\*fail\*\*) \|", re.MULTILINE)


def results(markdown: str) -> dict[str, bool]:
    """Scenario name to passed, from chaos.run's results table."""
    return {name: outcome == "pass" for name, outcome in ROW.findall(markdown)}


def fixed(issue_body: str, passed: set[str]) -> bool:
    """Every scenario the issue says failed passed in this run."""
    failed = {name for name, ok in results(issue_body).items() if not ok}
    return bool(failed) and failed <= passed


def to_close(issues: list[dict], ref: str, passed: set[str]) -> list[dict]:
    prefix = TITLE.format(ref=ref)
    return [i for i in issues if i["title"].startswith(prefix) and fixed(i["body"], passed)]


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", required=True, help="the branch the run tested")
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--repo", help="owner/name (default: gh's current repository)")
    parser.add_argument("summaries", nargs="+", type=Path, help="this run's summary.md files")
    args = parser.parse_args(argv)

    ran = {}
    for path in args.summaries:
        ran |= results(path.read_text())
    passed = {name for name, ok in ran.items() if ok}
    repo = ["--repo", args.repo] if args.repo else []
    listed = gh(
        "issue", "list", *repo, "--label", LABEL, "--state", "open",
        "--limit", "100", "--json", "number,title,body",
    )  # fmt: skip
    for issue in to_close(json.loads(listed), args.ref, passed):
        comment = f"Fixed: the chaos suite passed on `{args.ref}` in {args.run_url}."
        gh("issue", "close", str(issue["number"]), *repo, "--comment", comment)
        print(f"Closed #{issue['number']}: {issue['title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
