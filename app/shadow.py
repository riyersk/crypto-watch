"""Shadow test on staging: the candidate and the production model score the same live hour.

Each completed hour, staging scores its candidate (the challenger, ``@staging``)
and the production model (the champion, ``@production``) on the same window
from the online store, and records both results. Only the challenger's own
predictions are ever served; the champion is loaded for this comparison only.

Records go to a Redis stream per challenger version, so a new challenger starts
a new series by itself. Each entry's ID is its hour, and Redis only accepts IDs
newer than the last one, so an hour is recorded once even when several
processes (the blue and green slots, a restart) try to record it.

The records are evidence for the promotion decision (#69), not data to keep:
both models and their inputs can be recreated from MLflow and the raw archive.
Once a version is decided, ``ShadowStore.decide`` deletes its series and marks
it decided, so a process still holding that challenger can't recreate it.
"""

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Literal, Protocol

import pandas as pd
import redis

from app.live import Freshness, model_input
from app.models import LoadedModel

logger = logging.getLogger(__name__)

KEY_PREFIX = "crypto-watch:shadow"
# Set by the chaos suite while it disturbs staging (chaos/run.py); hours
# recorded meanwhile are marked and left out of the evaluation.
CHAOS_KEY = "crypto-watch:chaos:active"
INTERVAL_ENV = "SHADOW_INTERVAL_SECONDS"
# Windows arrive once an hour; checking every minute records each within a minute.
DEFAULT_INTERVAL_SECONDS = 60.0

Result = Literal["recorded", "already_recorded", "decided", "no_features", "no_challenger", "error"]


@dataclass(frozen=True)
class ModelScore:
    """One model's result for an hour: probabilities and latency, or the error."""

    registry_version: str | None
    model_version: str | None
    probabilities: dict[str, float] | None = None
    latency_ms: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class ShadowRecord:
    bar_time: pd.Timestamp
    recorded_at: pd.Timestamp
    challenger: ModelScore
    champion: ModelScore
    disturbed: bool = False  # recorded while the chaos suite was running on staging

    def to_json(self) -> str:
        return json.dumps(
            {
                "bar_time": self.bar_time.isoformat(),
                "recorded_at": self.recorded_at.isoformat(),
                "challenger": asdict(self.challenger),
                "champion": asdict(self.champion),
                "disturbed": self.disturbed,
            }
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> "ShadowRecord":
        data = json.loads(text)
        return cls(
            bar_time=pd.Timestamp(data["bar_time"]).tz_convert("UTC"),
            recorded_at=pd.Timestamp(data["recorded_at"]).tz_convert("UTC"),
            challenger=ModelScore(**data["challenger"]),
            champion=ModelScore(**data["champion"]),
            disturbed=bool(data.get("disturbed", False)),
        )


def stream_id(bar_time: pd.Timestamp) -> str:
    """The hour as a stream entry ID (milliseconds since the epoch)."""
    return f"{int(bar_time.timestamp() * 1000)}-0"


def bar_time_of(entry_id: str | bytes) -> pd.Timestamp:
    if isinstance(entry_id, bytes):
        entry_id = entry_id.decode()
    return pd.Timestamp(int(entry_id.split("-")[0]), unit="ms", tz="UTC")


class ShadowStore:
    """Shadow records in Redis, one stream per coin and challenger version.

    Keys (``<prefix>`` is ``crypto-watch:shadow``):

    - ``<prefix>:<coin>:<challenger>``: the stream, one entry per hour
    - ``<prefix>:<coin>:series``: hash of challenger -> first hour recorded
    - ``<prefix>:<coin>:decided``: set of challengers already decided
    """

    def __init__(self, client: redis.Redis, prefix: str = KEY_PREFIX) -> None:
        self.client = client
        self.prefix = prefix

    def series_key(self, coin: str, challenger: str) -> str:
        return f"{self.prefix}:{coin}:{challenger}"

    def index_key(self, coin: str) -> str:
        return f"{self.prefix}:{coin}:series"

    def decided_key(self, coin: str) -> str:
        return f"{self.prefix}:{coin}:decided"

    def is_decided(self, coin: str, challenger: str) -> bool:
        return bool(self.client.sismember(self.decided_key(coin), challenger))

    def last_bar(self, coin: str, challenger: str) -> pd.Timestamp | None:
        """The newest hour recorded for this challenger, if any."""
        newest = self.client.xrevrange(self.series_key(coin, challenger), count=1)
        return bar_time_of(newest[0][0]) if newest else None

    def add(self, coin: str, record: ShadowRecord) -> Result:
        """Append ``record`` unless its hour is already recorded or the challenger is decided.

        Runs in a transaction watching the stream and the decided set, so it
        can't race another recorder or a ``decide`` call.
        """
        challenger = record.challenger.registry_version
        if challenger is None:
            raise ValueError("Shadow records need a challenger loaded from the registry")
        key = self.series_key(coin, challenger)
        decided = self.decided_key(coin)

        def append(pipe: redis.client.Pipeline) -> Result:
            if pipe.sismember(decided, challenger):
                return "decided"
            newest = pipe.xrevrange(key, count=1)
            if newest and bar_time_of(newest[0][0]) >= record.bar_time:
                return "already_recorded"
            pipe.multi()
            pipe.xadd(key, {"record": record.to_json()}, id=stream_id(record.bar_time))
            pipe.hsetnx(self.index_key(coin), challenger, record.bar_time.isoformat())
            return "recorded"

        return self.client.transaction(append, key, decided, value_from_callable=True)

    def series(self, coin: str) -> dict[str, pd.Timestamp]:
        """Each challenger with records, and the first hour recorded for it."""
        index = self.client.hgetall(self.index_key(coin))
        return {
            name.decode(): pd.Timestamp(first.decode()).tz_convert("UTC")
            for name, first in index.items()
        }

    def read(self, coin: str, challenger: str) -> list[ShadowRecord]:
        """All records for a challenger, oldest hour first."""
        entries = self.client.xrange(self.series_key(coin, challenger))
        return [ShadowRecord.from_json(fields[b"record"]) for _, fields in entries]

    def chaos_active(self) -> bool:
        return bool(self.client.exists(CHAOS_KEY))

    def announce_chaos(self, seconds: int, note: str = "chaos suite") -> None:
        """Mark the next ``seconds`` as disturbed (the key expires by itself)."""
        self.client.set(CHAOS_KEY, note, ex=max(1, int(seconds)))

    def decide(self, coin: str, challenger: str) -> None:
        """Delete a challenger's records after the promotion decision, and keep them deleted."""
        pipe = self.client.pipeline(transaction=True)
        pipe.sadd(self.decided_key(coin), challenger)
        pipe.delete(self.series_key(coin, challenger))
        pipe.hdel(self.index_key(coin), challenger)
        pipe.execute()


def score(loaded: LoadedModel | None, live: Freshness) -> ModelScore:
    """Score the live window with one model; failures become the record's error."""
    if loaded is None:
        return ModelScore(None, None, error="No model loaded")
    predictor = loaded.predictor
    start = time.perf_counter()
    try:
        probabilities = predictor.predict_proba(model_input(live.window, predictor))
    except Exception as err:  # any failure is a result the shadow test must record
        return ModelScore(loaded.registry_version, predictor.version, error=str(err))
    latency_ms = (time.perf_counter() - start) * 1000
    return ModelScore(
        loaded.registry_version, predictor.version, probabilities, round(latency_ms, 3)
    )


class ShadowRecorder:
    """Records each fresh hour once for the current challenger (see the module docstring)."""

    def __init__(
        self,
        store: ShadowStore,
        coin: str,
        freshness: Callable[[], Freshness],
        models: Callable[[], tuple[LoadedModel | None, LoadedModel | None]],
        clock: Callable[[], pd.Timestamp],
        metrics=None,
    ) -> None:
        self.store = store
        self.coin = coin
        self.freshness = freshness
        self.models = models  # (challenger, champion), read once per tick
        self.clock = clock
        self.metrics = metrics

    def tick(self) -> Result:
        """Record the newest hour if it's fresh and not recorded yet; never raises."""
        try:
            result = self._tick()
        except redis.RedisError as err:
            logger.warning("Shadow test can't reach Redis: %s", err)
            result = "error"
        except Exception:
            logger.exception("Shadow test failed")
            result = "error"
        if self.metrics is not None:
            self.metrics.shadow_records.labels(result).inc()
        return result

    def _tick(self) -> Result:
        challenger, champion = self.models()
        if challenger is None or challenger.registry_version is None:
            return "no_challenger"
        live = self.freshness()
        if live.status != "fresh":
            return "no_features"

        version = challenger.registry_version
        if self.store.is_decided(self.coin, version):
            return "decided"
        last = self.store.last_bar(self.coin, version)
        if last is not None and last >= live.window.bar_time:
            return "already_recorded"  # the usual case: checked again within the hour

        record = ShadowRecord(
            bar_time=live.window.bar_time,
            recorded_at=self.clock(),
            challenger=score(challenger, live),
            champion=score(champion, live),
            disturbed=self.store.chaos_active(),
        )
        result = self.store.add(self.coin, record)
        if result == "recorded":
            self._count(record)
            logger.info(
                "Shadow test: recorded %s for %s vs %s%s",
                record.bar_time.isoformat(),
                version,
                record.champion.registry_version,
                " (disturbed: chaos on staging)" if record.disturbed else "",
            )
        return result

    def _count(self, record: ShadowRecord) -> None:
        if self.metrics is None:
            return
        for role, model_score in (("challenger", record.challenger), ("champion", record.champion)):
            if model_score.error is not None:
                self.metrics.shadow_errors.labels(role).inc()
        self.metrics.shadow_last_bar.set(record.bar_time.timestamp())


def interval_from_env() -> float:
    value = os.environ.get(INTERVAL_ENV)
    return float(value) if value else DEFAULT_INTERVAL_SECONDS


class Ticker(Protocol):
    def tick(self) -> str: ...


class ShadowLoop:
    """Calls ``recorder.tick`` every ``interval`` seconds in a background thread.

    Also runs production's prediction log (``app.predictions``), which works the same way.
    """

    def __init__(self, recorder: Ticker, interval: float, name: str = "shadow-test") -> None:
        self.recorder = recorder
        self.interval = interval
        self.name = name
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()
        logger.info("%s running every %.0f seconds", self.name, self.interval)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.recorder.tick()
            self._stop.wait(self.interval)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
