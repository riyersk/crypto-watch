import json

from chaos import close_issues

FAILED_DISK = """## Chaos suite (staging)

| Scenario | Result | Checks |
|---|---|---|
| kill-live | pass | pass: 99.86% of 722 requests succeeded |
| disk-full | **fail** | **fail**: /reload 200: unchanged<br>pass: /reload 200 in 1.6 s |

Run: https://github.com/x/y/actions/runs/1
"""

ALL_PASS = """| Scenario | Result | Checks |
|---|---|---|
| kill-live | pass | pass: fine |
| disk-full | pass | pass: /reload 422 with 0 KB free |
"""


def issue(number, ref, body=FAILED_DISK):
    return {
        "number": number,
        "title": f"Chaos suite failed on staging ({ref}, 2026-11-10)",
        "body": body,
    }


def test_results_reads_the_table():
    assert close_issues.results(FAILED_DISK) == {"kill-live": True, "disk-full": False}


def test_an_issue_is_fixed_once_its_failed_scenarios_pass():
    passed = {name for name, ok in close_issues.results(ALL_PASS).items() if ok}

    assert close_issues.fixed(FAILED_DISK, passed)
    assert not close_issues.fixed(FAILED_DISK, {"kill-live"})  # disk-full wasn't run
    assert not close_issues.fixed("no table here", passed)


def test_only_issues_for_the_same_branch_are_closed():
    issues = [issue(117, "release/v1.5.0"), issue(130, "develop"), issue(131, "release/v1.5")]

    closing = close_issues.to_close(issues, "release/v1.5.0", {"kill-live", "disk-full"})

    assert [i["number"] for i in closing] == [117]


def test_main_closes_with_a_comment(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    summary.write_text(ALL_PASS)
    calls = []

    def fake_gh(*args):
        calls.append(args)
        if args[:2] == ("issue", "list"):
            return json.dumps([issue(117, "release/v1.5.0"), issue(118, "develop")])
        return ""

    monkeypatch.setattr(close_issues, "gh", fake_gh)

    args = ["--ref", "release/v1.5.0", "--run-url", "https://run/2", str(summary)]
    assert close_issues.main(args) == 0

    closes = [c for c in calls if c[:2] == ("issue", "close")]
    assert len(closes) == 1 and closes[0][2] == "117"
    assert "https://run/2" in closes[0][-1]
