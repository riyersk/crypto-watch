"""Run chaos scenarios against staging and judge each against the SLOs.

    python3 -m chaos.run --host <staging private IP> kill-live cpu oom
    python3 -m chaos.run --host <staging private IP> release      # the release gate's set
    python3 -m chaos.run --host <staging private IP> weekly       # everything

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
SWAP_S = 30.0  # a /reload completes within 30 s
REFRESH_S = 10.0  # the API refreshes the window from Redis this often (app/live.py)
BROKEN_IMAGE = "busybox:1.36.1"  # starts, but isn't the API: the deploy's checks must refuse it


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
    predict_max_ms: float = 0.0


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
        predict_max_ms=value("http_req_duration{endpoint:predict}", "max"),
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

    def reload(self) -> tuple[int, dict, float]:
        """POST /reload on the live slot: (HTTP status, body, seconds it took)."""
        start = time.monotonic()
        lines = self.run("reload").strip().splitlines()
        elapsed = time.monotonic() - start
        body = json.loads(lines[0]) if len(lines) > 1 and lines[0].startswith("{") else {}
        return int(lines[-1]), body, elapsed

    def live_health(self) -> dict:
        return json.loads(self.run("live-health"))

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
    """1. The live container crashes mid-request: the standby slot serves; it's back in 30 s."""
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
        restarted is not None and restarted <= RECOVERY_S,
        f"the {live} container was serving again after {restarted:.0f} s (SLO {RECOVERY_S:.0f} s)"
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
    """7. The host reboots: everything comes back without a person, within 5 minutes.

    Measured from the reboot command to the first live /predict served by the
    *new* boot (a different boot ID): Nginx and the containers answer for a
    while during shutdown, so an answer alone doesn't mean the host came back.
    """
    result = Result("reboot")
    precondition(staging, result)
    before = staging.run("boot-id").strip()
    start = time.monotonic()
    staging.run("reboot")

    def booted_again() -> bool:
        return staging.run("boot-id").strip() not in ("", before)

    rebooted = wait_until(booted_again, timeout=REBOOT_S * 2, every=3.0)
    back = None
    serving = rebooted is not None and wait_until(
        staging.predict_ok, timeout=REBOOT_S * 2, every=1.0
    )
    if serving is not None and serving is not False:
        back = time.monotonic() - start
    result.measured["boot_id_before"] = before
    result.check(
        "rebooted",
        rebooted is not None,
        f"the host was up again with a new boot after {rebooted:.0f} s"
        if rebooted is not None
        else f"the host still had its old boot ID after {REBOOT_S * 2:.0f} s: it didn't reboot",
    )
    result.check(
        "back",
        back is not None and back <= REBOOT_S,
        f"live /predict worked again {back:.0f} s after the reboot command (limit {REBOOT_S:.0f} s)"
        if back is not None
        else "live /predict didn't work again after the reboot",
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


def timed_predict(base_url: str, timeout: float = 30.0) -> tuple[int, float]:
    """One live POST /predict: (HTTP status, or 0 if no answer; seconds it took)."""
    request = urllib.request.Request(f"{base_url}/predict", data=b"", method="POST")
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
    except urllib.error.HTTPError as err:
        status = err.code
    except (urllib.error.URLError, OSError):
        status = 0
    return status, time.monotonic() - start


def wait_until(condition: Callable[[], bool], timeout: float, every: float = 2.0) -> float | None:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            if condition():
                return time.monotonic() - start
        except Exception:  # the thing being waited for is still down
            pass
        time.sleep(every)
    return None


def judge_swap(result: Result, status: int, elapsed: float) -> None:
    result.measured["swap"] = {"status": status, "seconds": round(elapsed, 1)}
    result.check(
        "model swap",
        status == 200 and elapsed <= SWAP_S,
        f"/reload {status} in {elapsed:.1f} s (SLO {SWAP_S:.0f} s)",
    )


def scenario_corrupt_model(staging: Staging, args, out: Path) -> Result:
    """2. A corrupt cached model, MLflow unreachable: /reload refuses, serving goes on."""
    result = Result("corrupt-model")
    precondition(staging, result)
    serving = staging.live_health()["model_registry_version"]
    probe = Probe(staging.base_url)
    probe.start()
    staging.run("corrupt-cache")
    staging.run("block", "5000")  # so the corrupt copy can't simply be downloaded again
    status, body, _ = staging.reload()
    result.check(
        "rejected",
        status == 422 and "still serving" in body.get("detail", ""),
        f"/reload {status}: {body.get('detail', body)}",
    )
    result.check(
        "still serving",
        staging.live_health()["model_registry_version"] == serving and staging.predict_ok(),
        f"live /predict still answers with {serving}",
    )
    staging.run("restore")  # MLflow reachable again: the next reload repairs the cache
    judge_swap(result, *staging.reload()[::2])
    judge_outage(result, probe.stop())
    return result


def scenario_registry_partition(staging: Staging, args, out: Path) -> Result:
    """3. MLflow unreachable when the container starts: it serves the model from its cache."""
    result = Result("registry-partition")
    precondition(staging, result)
    serving = staging.live_health()["model_registry_version"]
    probe = Probe(staging.base_url)
    probe.start()
    staging.run("block", "5000")
    staging.run("restart-live")
    back = wait_until(
        lambda: staging.live_health()["model_registry_version"] == serving, timeout=120
    )
    result.check(
        "started from the cache",
        back is not None,
        f"the restarted container serves {serving} from its cache after {back:.0f} s"
        if back is not None
        else f"the restarted container didn't serve {serving} within 120 s",
    )
    judge_outage(result, probe.stop())
    return result


def scenario_redis_partition(staging: Staging, args, out: Path) -> Result:
    """4. Redis unreachable: the API keeps serving the window in memory and says Redis is down."""
    result = Result("redis-partition")
    precondition(staging, result)
    staging.run("block", "6379")
    time.sleep(REFRESH_S + 5)  # long enough for the background refresh to notice
    status, elapsed = timed_predict(staging.base_url)
    result.measured["partitioned_predict"] = {"status": status, "seconds": round(elapsed, 2)}
    result.check(
        "keeps serving",
        status == 200 and elapsed <= P99_MS / 1000 * 5,
        f"live /predict answered {status} in {elapsed * 1000:.0f} ms from the window in memory",
    )
    features = staging.live_health()["features"]
    result.check(
        "says Redis is down",
        features.get("store") == "unavailable" and features["status"] == "fresh",
        f"/health: features {features['status']}, Redis {features.get('store')}",
    )
    staging.run("restore")
    back = wait_until(
        lambda: staging.live_health()["features"].get("store") == "ok", timeout=60, every=2.0
    )
    result.check(
        "sees Redis again",
        back is not None,
        f"/health reported Redis ok {back:.0f} s after it was reachable"
        if back is not None
        else "/health didn't report Redis ok within 60 s",
    )
    return result


def scenario_network(staging: Staging, args, out: Path) -> Result:
    """8. A slow, then lossy, network to the ops instance: does the SLO still hold?"""
    result = Result("network")
    precondition(staging, result)
    for kind, value, label in (("delay", "2000", "2 s delay"), ("loss", "20", "20% loss")):
        load = Load(staging.base_url, args.rate, 45, out / kind, args.k6_image)
        time.sleep(5)
        staging.run("netem", kind, value)
        summary = load.wait()
        staging.run("restore")
        time.sleep(5)
        result.measured[kind] = asdict(summary)
        result.check(
            f"{label}: availability",
            summary.availability >= AVAILABILITY,
            f"{summary.availability:.2%} of {summary.requests} requests succeeded",
        )
        result.check(
            f"{label}: latency",
            summary.predict_p99_ms <= P99_MS,
            f"/predict p99 {summary.predict_p99_ms:.0f} ms, "
            f"slowest {summary.predict_max_ms:.0f} ms (SLO {P99_MS:.0f} ms)",
        )
    return result


def ansible_deploy(staging: Staging, image: str) -> subprocess.CompletedProcess:
    """Run the real blue/green playbook against staging, as deploy.yml does."""
    env = {**os.environ, "CW_STAGING_HOST": staging.host}
    return subprocess.run(
        [
            "uv", "run", "--no-sync", "--directory", "ansible",
            "ansible-playbook", "playbooks/deploy.yml", "--limit", "staging",
            "--private-key", os.environ["DEPLOY_KEY"], "-e", f"image={image}",
        ],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900,
    )  # fmt: skip


def scenario_broken_release(staging: Staging, args, out: Path) -> Result:
    """9. A release that doesn't start: blue/green refuses to switch; the live slot serves."""
    result = Result("broken-release")
    before = precondition(staging, result)
    live_image = staging.run("live-image").strip()
    probe, load = (
        Probe(staging.base_url),
        Load(staging.base_url, args.rate, 150, out, args.k6_image),
    )
    probe.start()
    deploy = ansible_deploy(staging, BROKEN_IMAGE)
    (out / "broken-deploy.log").write_text(deploy.stdout + deploy.stderr)
    after = staging.status()
    judge_load(result, load.wait())
    judge_outage(result, probe.stop())
    result.check(
        "refused",
        deploy.returncode != 0,
        "the deploy failed its checks and didn't switch"
        if deploy.returncode != 0
        else "the broken image was deployed",
    )
    result.check(
        "live slot unchanged",
        after["live"] == before["live"],
        f"live slot {before['live']} before, {after['live']} after",
    )
    # Restore the standby slot (the failed deploy replaced it): deploy the live image again.
    restored = ansible_deploy(staging, live_image)
    (out / "restore-deploy.log").write_text(restored.stdout + restored.stderr)
    result.check(
        "standby restored",
        restored.returncode == 0,
        f"redeployed {live_image} to the other slot"
        if restored.returncode == 0
        else "redeploying the live image failed; see restore-deploy.log",
    )
    return result


def scenario_disk_full(staging: Staging, args, out: Path) -> Result:
    """11. The disk is full when a model must be downloaded: /reload refuses, serving goes on."""
    result = Result("disk-full")
    precondition(staging, result)
    serving = staging.live_health()["model_registry_version"]
    probe = Probe(staging.base_url)
    probe.start()
    staging.run("drop-cache")  # the next reload has to download and write it
    staging.run("fill-disk")  # and keeps it full until restore
    free_kb = int(staging.run("free-kb").strip())
    status, body, _ = staging.reload()
    result.measured["free_kb_at_reload"] = free_kb
    result.check(
        "rejected",
        status == 422 and "still serving" in body.get("detail", ""),
        f"/reload {status} with {free_kb} KB free: {body.get('detail', body)}",
    )
    result.check(
        "still serving",
        staging.live_health()["model_registry_version"] == serving and staging.predict_ok(),
        f"live /predict still answers with {serving}",
    )
    staging.run("restore")  # space again: the next reload downloads the model
    judge_swap(result, *staging.reload()[::2])
    judge_outage(result, probe.stop())
    return result


def scenario_bad_model(staging: Staging, args, out: Path) -> Result:
    """10. A useless model: the evaluation gate and the KS test must stop it."""
    result = Result("bad-model")
    out.mkdir(parents=True, exist_ok=True)
    report = out / "bad-model.json"
    done = subprocess.run(
        ["uv", "run", "--no-sync", "python", "-m", "chaos.bad_model",
         "--raw-root", str(args.raw_root), "--output", str(report)],
        cwd=ROOT, capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    sys.stderr.write(done.stderr[-4000:])
    if done.returncode != 0 or not report.exists():
        raise RuntimeError(f"chaos.bad_model failed ({done.returncode}); see the log")
    found = json.loads(report.read_text())
    result.measured.update(found)
    gate = found["gate"]
    result.check(
        "evaluation gate",
        not gate["registered"],
        f"not registered: {gate['detail']}" if not gate["registered"] else "it was registered",
    )
    ks = found["ks"]
    if "skipped" in ks:
        result.check("KS test", True, f"skipped: {ks['skipped']}")
    else:
        failed = ", ".join(ks.get("review_failed", [])) or "none"
        result.check(
            "validation",
            ks["blocked"],
            f"max KS {ks['max_statistic']:.3f} vs version {ks['vs_production_version']} "
            f"(noise up to {ks['threshold']}); {ks.get('status', '?')}, "
            f"review checks failed: {failed}",
        )
    result.check(
        "aliases unchanged",
        found["aliases_unchanged"],
        "staging and production never moved; the forced version was deleted",
    )
    return result


SCENARIOS: dict[str, Callable[[Staging, argparse.Namespace, Path], Result]] = {
    "kill-live": scenario_kill_live,
    "cpu": scenario_cpu,
    "oom": scenario_oom,
    "reboot": scenario_reboot,
    "breaking-point": scenario_breaking_point,
    "corrupt-model": scenario_corrupt_model,
    "registry-partition": scenario_registry_partition,
    "redis-partition": scenario_redis_partition,
    "network": scenario_network,
    "broken-release": scenario_broken_release,
    "disk-full": scenario_disk_full,
    "bad-model": scenario_bad_model,
}

# The release gate runs everything that's quick and leaves staging serving
# throughout; the weekly run adds the reboot (minutes of downtime), the
# breaking point (long) and the bad model (a model-stream check).
GROUPS = {
    "release": [
        "kill-live", "cpu", "oom", "corrupt-model", "registry-partition",
        "redis-partition", "network", "broken-release", "disk-full",
    ],
}  # fmt: skip
GROUPS["weekly"] = [*GROUPS["release"], "bad-model", "breaking-point", "reboot"]


def expand(names: list[str]) -> list[str]:
    """Scenario names, with groups (release, weekly) expanded, in order, without repeats."""
    out: list[str] = []
    for name in names:
        for scenario in GROUPS.get(name, [name]):
            if scenario not in out:
                out.append(scenario)
    return out


# ---- Reporting ----------------------------------------------------------------


def short(text: str, limit: int = 240) -> str:
    """One line, at most ``limit`` characters, for the results table (results.json keeps it all)."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def markdown(results: list[Result]) -> str:
    lines = ["## Chaos suite (staging)", "", "| Scenario | Result | Checks |", "|---|---|---|"]
    for r in results:
        if r.error:
            detail = f"error: {short(r.error)}"
        else:
            detail = "<br>".join(
                f"{'pass' if c.passed else '**fail**'}: {short(c.detail)}" for c in r.checks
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
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("scenarios", nargs="+", choices=[*SCENARIOS, *GROUPS])
    args = parser.parse_args(argv)
    args.rates = tuple(args.rates)
    args.scenarios = expand(args.scenarios)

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
