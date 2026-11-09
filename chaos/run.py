"""Run chaos scenarios against staging and judge each against the SLOs.

    python3 -m chaos.run --host <staging private IP> kill-live cpu oom
    python3 -m chaos.run --host <staging private IP> breaking-point

Runs on the CI runner (chaos.yml), which reaches staging over the VPC. Faults
are injected through chaos/host.sh over SSH (deploy key in $DEPLOY_KEY), and
host.sh refuses to run anywhere but staging. Load comes from k6 in Docker
(chaos/k6/load.js); a probe sends a live /predict every quarter second to time
outages. Staging is always restored afterwards, even when a scenario fails.

Results go to chaos/results/<time>/ (results.json, summary.md) and, in
GitHub Actions, the job summary. Exit 1 if any scenario fails. Standard
library only. See docs/ops/chaos.md.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ON_HOST = ROOT / "ops" / "cd-model" / "on-host.sh"
HOST_SCRIPT = ROOT / "chaos" / "host.sh"
K6_SCRIPTS = ROOT / "chaos" / "k6"
K6_IMAGE = "grafana/k6:1.0.0"

# The SLOs (docs/project_proposal.md), plus how long a rebooted host may take.
AVAILABILITY = 0.995
P99_MS = 200.0
FAILOVER_S = 10.0
RECOVERY_S = 30.0
REBOOT_S = 300.0
BREAKING_POINT_RATES = (5, 10, 20, 40, 80, 160)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class Result:
    scenario: str
    checks: list[Check] = field(default_factory=list)
    measured: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks)

    def check(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append(Check(name, bool(passed), detail))


# ---- Measurements -------------------------------------------------------------


def longest_outage(samples: list[tuple[float, bool]]) -> float:
    """Longest time from a failed request until the next success, in seconds.

    An outage still going at the end counts until the last sample.
    """
    longest, started = 0.0, None
    for at, ok in samples:
        if not ok and started is None:
            started = at
        elif ok and started is not None:
            longest = max(longest, at - started)
            started = None
    if started is not None and samples:
        longest = max(longest, samples[-1][0] - started)
    return longest


@dataclass(frozen=True)
class LoadSummary:
    requests: int
    availability: float  # share of requests that succeeded (status < 400)
    predict_p99_ms: float
    dropped: int  # requests k6 couldn't start in time (the server fell behind)


def load_summary(data: dict) -> LoadSummary:
    """The numbers the scenarios judge, from k6's JSON summary."""
    metrics = data["metrics"]

    def value(name: str, stat: str, default: float = 0.0) -> float:
        return float(metrics.get(name, {}).get("values", {}).get(stat, default))

    return LoadSummary(
        requests=int(value("http_reqs", "count")),
        availability=1.0 - value("http_req_failed", "rate"),
        predict_p99_ms=value("http_req_duration{endpoint:predict}", "p(99)"),
        dropped=int(value("dropped_iterations", "count")),
    )


def breaking_point(
    rates: tuple[int, ...], run_at: Callable[[int], LoadSummary]
) -> tuple[int | None, dict[int, LoadSummary]]:
    """Highest rate (requests per second) within the SLO, stepping up until one isn't."""
    best, tried = None, {}
    for rate in rates:
        summary = run_at(rate)
        tried[rate] = summary
        within = (
            summary.availability >= AVAILABILITY
            and summary.predict_p99_ms <= P99_MS
            and summary.dropped == 0
        )
        if not within:
            break
        best = rate
    return best, tried


# ---- Staging, load and probe --------------------------------------------------


class Staging:
    def __init__(self, host: str) -> None:
        self.host = host
        self.base_url = f"http://{host}"

    def run(self, command: str, *args: str, check: bool = True) -> str:
        env = {**os.environ, "HOST_SCRIPT": str(HOST_SCRIPT)}
        done = subprocess.run(
            [str(ON_HOST), self.host, command, *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        sys.stderr.write(done.stderr)
        if check and done.returncode != 0:
            raise RuntimeError(
                f"host.sh {command} failed ({done.returncode}): {done.stderr.strip()}"
            )
        return done.stdout

    def status(self) -> dict:
        return json.loads(self.run("status"))

    def predict_ok(self) -> bool:
        return post_predict(self.base_url)

    def wait(self, condition: Callable[[dict], bool], timeout: float) -> float | None:
        """Seconds until ``condition(status)`` holds, or None after ``timeout``."""
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            try:
                if condition(self.status()):
                    return time.monotonic() - start
            except (RuntimeError, ValueError, subprocess.TimeoutExpired):
                pass  # the host is restarting
            time.sleep(2)
        return None


def post_predict(base_url: str, timeout: float = 5.0) -> bool:
    request = urllib.request.Request(f"{base_url}/predict", data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


class Probe(threading.Thread):
    """A live /predict every ``interval`` seconds, recording when each succeeded or failed."""

    def __init__(self, base_url: str, interval: float = 0.25) -> None:
        super().__init__(daemon=True)
        self.base_url = base_url
        self.interval = interval
        self.samples: list[tuple[float, bool]] = []
        # Not `_stop`: threading.Thread uses that name itself (join() calls it).
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.samples.append((time.monotonic(), post_predict(self.base_url, timeout=2.0)))
            self._halt.wait(self.interval)

    def stop(self) -> list[tuple[float, bool]]:
        self._halt.set()
        self.join(timeout=10)
        return self.samples


class Load:
    """k6 in Docker for ``duration`` seconds at ``rate`` /predict requests per second."""

    def __init__(self, base_url: str, rate: int, duration: int, out_dir: Path, image: str) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = out_dir / "k6-summary.json"
        self.process = subprocess.Popen(
            [
                "docker", "run", "--rm",
                "--user", f"{os.getuid()}:{os.getgid()}",
                "-v", f"{K6_SCRIPTS}:/scripts:ro",
                "-v", f"{out_dir}:/results",
                "-e", f"BASE_URL={base_url}",
                "-e", f"RATE={rate}",
                "-e", f"DURATION={duration}s",
                "-e", f"SUMMARY=/results/{self.summary_path.name}",
                image, "run", "--quiet", "/scripts/load.js",
            ],
            stdout=subprocess.DEVNULL,
            stderr=sys.stderr,
        )  # fmt: skip

    def wait(self) -> LoadSummary:
        code = self.process.wait(timeout=600)
        if not self.summary_path.exists():
            raise RuntimeError(f"k6 wrote no summary (exit {code}); see its output above")
        return load_summary(json.loads(self.summary_path.read_text()))


# ---- Scenarios ----------------------------------------------------------------


def both_slots_healthy(status: dict) -> bool:
    return all(s["state"] == "running" and s["health"] == 200 for s in status["slots"].values())


def precondition(staging: Staging, result: Result) -> dict:
    status = staging.status()
    result.measured["before"] = status
    if not both_slots_healthy(status):
        raise RuntimeError(
            f"Staging isn't ready: both slots must be healthy for failover: {status}"
        )
    if not staging.predict_ok():
        raise RuntimeError("Live /predict on staging doesn't return 200 (stale features?)")
    return status


def judge_load(result: Result, summary: LoadSummary, *, p99: bool = False) -> None:
    result.measured["load"] = asdict(summary)
    result.check(
        "availability",
        summary.availability >= AVAILABILITY,
        f"{summary.availability:.2%} of {summary.requests} requests succeeded "
        f"(SLO {AVAILABILITY:.1%})",
    )
    if p99:
        result.check(
            "latency",
            summary.predict_p99_ms <= P99_MS,
            f"/predict p99 {summary.predict_p99_ms:.0f} ms (SLO {P99_MS:.0f} ms)",
        )
        result.check(
            "no dropped requests",
            summary.dropped == 0,
            f"{summary.dropped} requests couldn't be sent in time",
        )


def judge_outage(result: Result, samples: list[tuple[float, bool]]) -> None:
    outage = longest_outage(samples)
    failed = sum(1 for _, ok in samples if not ok)
    result.measured["probe"] = {
        "requests": len(samples),
        "failed": failed,
        "longest_outage_s": outage,
    }
    result.check(
        "failover",
        outage < FAILOVER_S,
        f"longest outage {outage:.1f} s seen by the probe ({failed} of {len(samples)} failed; "
        f"SLO {FAILOVER_S:.0f} s)",
    )


def scenario_kill_live(staging: Staging, args, out: Path) -> Result:
    """1. The live container crashes mid-request: the standby slot serves; it restarts."""
    result = Result("kill-live")
    before = precondition(staging, result)
    live = before["live"]
    probe, load = Probe(staging.base_url), Load(staging.base_url, args.rate, 60, out, args.k6_image)
    probe.start()
    time.sleep(15)
    staging.run("kill-live")
    restarted = staging.wait(
        lambda s: (
            s["slots"][live]["restarts"] > before["slots"][live]["restarts"]
            and s["slots"][live]["health"] == 200
        ),
        timeout=90,
    )
    judge_load(result, load.wait())
    judge_outage(result, probe.stop())
    result.check(
        "restarted",
        restarted is not None and restarted <= 60,
        f"the {live} container was serving again after {restarted:.0f} s"
        if restarted is not None
        else f"the {live} container didn't come back within 90 s",
    )
    return result


def scenario_cpu(staging: Staging, args, out: Path) -> Result:
    """5. Every CPU saturated under load: p99 stays within the SLO, nothing is dropped."""
    result = Result("cpu")
    precondition(staging, result)
    load = Load(staging.base_url, args.rate, 90, out, args.k6_image)
    time.sleep(10)
    staging.run("stress", "70")
    judge_load(result, load.wait(), p99=True)
    return result


def scenario_oom(staging: Staging, args, out: Path) -> Result:
    """6. The live container runs out of memory: killed, restarted, serving again in 30 s."""
    result = Result("oom")
    before = precondition(staging, result)
    live = before["live"]
    probe, load = Probe(staging.base_url), Load(staging.base_url, args.rate, 60, out, args.k6_image)
    probe.start()
    time.sleep(15)
    staging.run("oom-live")  # returns once the container's memory ran out
    serving = staging.wait(
        lambda s: (
            s["slots"][live]["restarts"] > before["slots"][live]["restarts"]
            and s["slots"][live]["health"] == 200
        ),
        timeout=120,
    )
    judge_load(result, load.wait())
    judge_outage(result, probe.stop())
    result.check(
        "recovered",
        serving is not None and serving <= RECOVERY_S,
        f"the {live} container was killed, restarted and loaded its model in {serving:.0f} s "
        f"(SLO {RECOVERY_S:.0f} s)"
        if serving is not None
        else f"the {live} container wasn't serving again within 120 s",
    )
    return result


def scenario_reboot(staging: Staging, args, out: Path) -> Result:
    """7. The host reboots: everything comes back without a person, within 5 minutes."""
    result = Result("reboot")
    precondition(staging, result)
    probe = Probe(staging.base_url, interval=1.0)
    probe.start()
    start = time.monotonic()
    staging.run("reboot")
    time.sleep(10)  # let it go down
    back = None
    while time.monotonic() - start < REBOOT_S * 2:
        if staging.predict_ok():
            back = time.monotonic() - start
            break
        time.sleep(2)
    samples = probe.stop()
    result.measured["probe"] = {
        "requests": len(samples),
        "failed": sum(1 for _, ok in samples if not ok),
    }
    result.check(
        "back",
        back is not None and back <= REBOOT_S,
        f"live /predict worked again {back:.0f} s after the reboot (limit {REBOOT_S:.0f} s)"
        if back is not None
        else f"live /predict didn't work again within {REBOOT_S * 2:.0f} s",
    )
    slots = staging.wait(both_slots_healthy, timeout=180)
    result.check(
        "both slots",
        slots is not None,
        "both slots running and healthy" if slots is not None else "a slot didn't come back",
    )
    return result


def scenario_breaking_point(staging: Staging, args, out: Path) -> Result:
    """Capacity: the highest /predict rate one host serves within the SLO."""
    result = Result("breaking-point")
    precondition(staging, result)

    def run_at(rate: int) -> LoadSummary:
        summary = Load(staging.base_url, rate, 45, out / f"rate-{rate}", args.k6_image).wait()
        print(
            f"  {rate:>4} req/s: {summary.availability:.2%} ok, "
            f"p99 {summary.predict_p99_ms:.0f} ms, {summary.dropped} dropped",
            file=sys.stderr,
        )
        time.sleep(10)  # let the host settle between steps
        return summary

    best, tried = breaking_point(args.rates, run_at)
    result.measured["steps"] = {str(r): asdict(s) for r, s in tried.items()}
    result.measured["breaking_point_rps"] = best
    result.check(
        "capacity",
        best is not None,
        f"stays within the SLO up to {best} /predict requests per second "
        f"(steps {', '.join(map(str, tried))})"
        if best is not None
        else f"misses the SLO even at {args.rates[0]} requests per second",
    )
    return result


SCENARIOS: dict[str, Callable[[Staging, argparse.Namespace, Path], Result]] = {
    "kill-live": scenario_kill_live,
    "cpu": scenario_cpu,
    "oom": scenario_oom,
    "reboot": scenario_reboot,
    "breaking-point": scenario_breaking_point,
}


# ---- Reporting ----------------------------------------------------------------


def markdown(results: list[Result]) -> str:
    lines = ["## Chaos suite (staging)", "", "| Scenario | Result | Checks |", "|---|---|---|"]
    for r in results:
        if r.error:
            detail = f"error: {r.error}"
        else:
            detail = "<br>".join(
                f"{'pass' if c.passed else '**fail**'}: {c.detail}" for c in r.checks
            )
        lines.append(f"| {r.scenario} | {'pass' if r.passed else '**fail**'} | {detail} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True, help="staging's private IP")
    parser.add_argument("--rate", type=int, default=10, help="/predict requests per second")
    parser.add_argument("--rates", type=int, nargs="+", default=list(BREAKING_POINT_RATES))
    parser.add_argument("--k6-image", default=K6_IMAGE)
    parser.add_argument("--out", type=Path, default=ROOT / "chaos" / "results")
    parser.add_argument("scenarios", nargs="+", choices=list(SCENARIOS))
    args = parser.parse_args(argv)
    args.rates = tuple(args.rates)

    staging = Staging(args.host)
    out = args.out / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    results = []
    for name in args.scenarios:
        print(f"== {name}", file=sys.stderr)
        try:
            result = SCENARIOS[name](staging, args, out / name)
        except Exception as err:  # a scenario that couldn't run is a failure, not a crash
            result = Result(name, error=str(err))
        finally:
            try:
                staging.run("restore")
                staging.wait(both_slots_healthy, timeout=180)
            except Exception as err:
                print(f"Restoring staging failed: {err}", file=sys.stderr)
        results.append(result)
        print(f"   {'pass' if result.passed else 'FAIL'}", file=sys.stderr)

    out.mkdir(parents=True, exist_ok=True)
    payload = [
        {"scenario": r.scenario, "passed": r.passed, "error": r.error,
         "checks": [asdict(c) for c in r.checks], "measured": r.measured}
        for r in results
    ]  # fmt: skip
    (out / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    summary = markdown(results)
    (out / "summary.md").write_text(summary)
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as step_summary:
            step_summary.write(summary)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
