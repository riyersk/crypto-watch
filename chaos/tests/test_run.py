import json

import pytest

from chaos import run


def test_longest_outage_runs_from_the_first_failure_to_the_next_success():
    samples = [(0.0, True), (1.0, False), (1.5, False), (4.0, True), (5.0, False), (5.5, True)]

    assert run.longest_outage(samples) == 3.0


def test_an_outage_still_going_counts_until_the_last_sample():
    assert run.longest_outage([(0.0, True), (2.0, False), (9.0, False)]) == 7.0


def test_no_failures_no_outage():
    assert run.longest_outage([(0.0, True), (1.0, True)]) == 0.0
    assert run.longest_outage([]) == 0.0


def k6_summary(requests=1000, failed_rate=0.001, p99=120.0, dropped=None) -> dict:
    metrics = {
        "http_reqs": {"values": {"count": requests}},
        "http_req_failed": {"values": {"rate": failed_rate}},
        "http_req_duration{endpoint:predict}": {"values": {"p(99)": p99}},
    }
    if dropped is not None:
        metrics["dropped_iterations"] = {"values": {"count": dropped}}
    return {"metrics": metrics}


def test_load_summary_reads_k6s_json():
    summary = run.load_summary(k6_summary(dropped=3))

    assert summary == run.LoadSummary(1000, pytest.approx(0.999), 120.0, 3)


def test_no_dropped_iterations_metric_means_none_dropped():
    assert run.load_summary(k6_summary()).dropped == 0


def summary_at(p99: float, availability: float = 1.0, dropped: int = 0) -> run.LoadSummary:
    return run.LoadSummary(100, availability, p99, dropped)


def test_breaking_point_is_the_last_rate_within_the_slo():
    p99s = {5: 20.0, 10: 40.0, 20: 90.0, 40: 350.0, 80: 900.0}

    best, tried = run.breaking_point((5, 10, 20, 40, 80), lambda r: summary_at(p99s[r]))

    assert best == 20
    assert list(tried) == [5, 10, 20, 40]  # stops at the first rate over the SLO


@pytest.mark.parametrize("bad", [summary_at(50.0, availability=0.98), summary_at(50.0, dropped=4)])
def test_errors_or_dropped_requests_also_end_the_search(bad):
    best, _ = run.breaking_point((5, 10), lambda r: summary_at(10.0) if r == 5 else bad)

    assert best == 5


def test_no_rate_within_the_slo():
    best, tried = run.breaking_point((5, 10), lambda r: summary_at(500.0))

    assert best is None
    assert list(tried) == [5]


def test_a_result_passes_only_when_every_check_does():
    result = run.Result("x")
    result.check("a", True, "fine")
    assert result.passed
    result.check("b", False, "broken")
    assert not result.passed
    assert not run.Result("y", error="couldn't start").passed


def test_judging_load_against_the_slo():
    result = run.Result("cpu")

    run.judge_load(result, summary_at(250.0, availability=0.999), p99=True)

    assert {c.name: c.passed for c in result.checks} == {
        "availability": True,
        "latency": False,
        "no dropped requests": True,
    }


def test_markdown_shows_each_check():
    ok, bad = run.Result("kill-live"), run.Result("oom", error="no backup slot")
    ok.check("failover", True, "longest outage 0.5 s")

    text = run.markdown([ok, bad])

    assert "| kill-live | pass | pass: longest outage 0.5 s |" in text
    assert "| oom | **fail** | error: no backup slot |" in text


class FakeStaging:
    def __init__(self, host):
        self.base_url = f"http://{host}"
        self.commands = []

    def run(self, command, *args, check=True):
        self.commands.append(command)
        return json.dumps({"live": "blue", "slots": {}})

    def wait(self, condition, timeout):
        return 1.0


def test_main_restores_staging_after_every_scenario_even_a_failing_one(
    tmp_path, monkeypatch, capsys
):
    staging = FakeStaging("10.0.0.1")
    monkeypatch.setattr(run, "Staging", lambda host: staging)

    def passes(staging, args, out):
        result = run.Result("kill-live")
        result.check("failover", True, "fine")
        return result

    def crashes(staging, args, out):
        raise RuntimeError("both slots must be healthy")

    monkeypatch.setitem(run.SCENARIOS, "kill-live", passes)
    monkeypatch.setitem(run.SCENARIOS, "cpu", crashes)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    code = run.main(["--host", "10.0.0.1", "--out", str(tmp_path), "kill-live", "cpu"])

    assert code == 1
    # Announced before, restored after each, and the announcement shortened at the end.
    assert staging.commands == ["chaos", "restore", "restore", "chaos"]
    [results] = list(tmp_path.glob("*/results.json"))
    saved = json.loads(results.read_text())
    assert [(r["scenario"], r["passed"]) for r in saved] == [("kill-live", True), ("cpu", False)]
    assert saved[1]["error"] == "both slots must be healthy"
    assert "| cpu | **fail** |" in capsys.readouterr().out


def test_k6_writes_its_summary_where_the_driver_reads_it(tmp_path, monkeypatch):
    started = {}

    class Process:
        def __init__(self, command, **kwargs):
            started["command"] = command

        def wait(self, timeout=None):
            # What k6 does with SUMMARY: write the file inside the mounted folder.
            name = next(a for a in started["command"] if a.startswith("SUMMARY="))
            inside = name.removeprefix("SUMMARY=/results/")
            (tmp_path / inside).write_text(json.dumps(k6_summary()))
            return 0

    monkeypatch.setattr(run.subprocess, "Popen", Process)

    summary = run.Load("http://10.0.0.1", 10, 60, tmp_path, "grafana/k6:1.0.0").wait()

    assert summary.requests == 1000
    assert f"{tmp_path}:/results" in started["command"]


def test_a_missing_k6_summary_is_a_clear_error(tmp_path, monkeypatch):
    class Process:
        def __init__(self, command, **kwargs):
            pass

        def wait(self, timeout=None):
            return 107

    monkeypatch.setattr(run.subprocess, "Popen", Process)

    with pytest.raises(RuntimeError, match="k6 wrote no summary \\(exit 107\\)"):
        run.Load("http://10.0.0.1", 10, 60, tmp_path, "grafana/k6:1.0.0").wait()


def test_the_probe_records_samples_until_stopped(monkeypatch):
    answers = iter([True, False, True])
    monkeypatch.setattr(run, "post_predict", lambda url, timeout=5.0: next(answers, True))
    probe = run.Probe("http://10.0.0.1", interval=0.01)

    probe.start()
    while len(probe.samples) < 3:
        pass
    samples = probe.stop()

    assert [ok for _, ok in samples[:3]] == [True, False, True]
    assert not probe.is_alive()


def test_groups_expand_in_order_without_repeats():
    assert run.expand(["kill-live", "release"])[:2] == ["kill-live", "cpu"]
    assert run.expand(["release"]) == run.GROUPS["release"]
    weekly = run.expand(["weekly"])
    assert weekly[: len(run.GROUPS["release"])] == run.GROUPS["release"]
    assert weekly[-3:] == ["bad-model", "breaking-point", "reboot"]
    assert len(weekly) == len(set(weekly))
    assert set(weekly) == set(run.SCENARIOS)


def test_the_release_gate_leaves_out_the_slow_and_disruptive_scenarios():
    assert not {"reboot", "breaking-point", "bad-model"} & set(run.GROUPS["release"])


def test_model_swap_is_judged_against_its_slo():
    fast, slow, refused = run.Result("a"), run.Result("b"), run.Result("c")

    run.judge_swap(fast, 200, 12.0)
    run.judge_swap(slow, 200, 45.0)
    run.judge_swap(refused, 422, 3.0)

    assert [fast.passed, slow.passed, refused.passed] == [True, False, False]


def test_main_accepts_a_group(tmp_path, monkeypatch):
    staging = FakeStaging("10.0.0.1")
    monkeypatch.setattr(run, "Staging", lambda host: staging)
    ran = []

    def record(name):
        def scenario(staging, args, out):
            ran.append(name)
            return run.Result(name)

        return scenario

    for name in run.SCENARIOS:
        monkeypatch.setitem(run.SCENARIOS, name, record(name))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    assert run.main(["--host", "10.0.0.1", "--out", str(tmp_path), "release"]) == 0
    assert ran == run.GROUPS["release"]


def test_nothing_runs_if_the_shadow_test_cant_be_told(tmp_path, monkeypatch):
    class Unreachable(FakeStaging):
        def run(self, command, *args, check=True):
            self.commands.append(command)
            if command == "chaos":
                raise RuntimeError("the live container isn't running")
            return super().run(command, *args, check=check)

    staging = Unreachable("10.0.0.1")
    monkeypatch.setattr(run, "Staging", lambda host: staging)
    ran = []
    monkeypatch.setitem(run.SCENARIOS, "cpu", lambda *a: ran.append("cpu"))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    assert run.main(["--host", "10.0.0.1", "--out", str(tmp_path), "cpu"]) == 1
    assert ran == []
    assert staging.commands == ["chaos"]
    [results] = list(tmp_path.glob("*/results.json"))
    assert "couldn't announce chaos" in json.loads(results.read_text())[0]["error"]
