"""Production's prediction log: what the served model predicted for each completed hour.

A prediction's true regime is known 6 hours later, so recording each hour's
prediction lets ``model.accuracy`` measure the live model against what actually
happened, and against the persistence baseline on the same hours.

Production scores the newest stored window once per completed hour (the same
input live ``/predict`` uses) and appends it to one Redis stream per coin.
Entry IDs are the hour, so each hour is recorded once however many processes
try. Entries older than ``RETENTION`` are dropped as new ones arrive: like the
shadow records, any prediction can be recreated offline from MLflow and the
raw archive, so nothing is archived.

Switched on with RECORD_PREDICTIONS=true (Ansible sets it on production only).
"""

import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Literal

import pandas as pd
import redis

from app.live import Freshness
from app.models import LoadedModel
from app.shadow import ModelScore, bar_time_of, score, stream_id

logger = logging.getLogger(__name__)

KEY_PREFIX = "crypto-watch:predictions"
ENABLED_ENV = "RECORD_PREDICTIONS"
RETENTION = pd.Timedelta(days=14)

Result = Literal["recorded", "already_recorded", "no_features", "no_model", "error"]


@dataclass(frozen=True)
class PredictionRecord:
    bar_time: pd.Timestamp
    recorded_at: pd.Timestamp
    score: ModelScore

    def to_json(self) -> str:
        return json.dumps(
            {
                "bar_time": self.bar_time.isoformat(),
                "recorded_at": self.recorded_at.isoformat(),
                "score": asdict(self.score),
            }
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> "PredictionRecord":
        data = json.loads(text)
        return cls(
            bar_time=pd.Timestamp(data["bar_time"]).tz_convert("UTC"),
            recorded_at=pd.Timestamp(data["recorded_at"]).tz_convert("UTC"),
            score=ModelScore(**data["score"]),
        )


class PredictionLog:
    """One Redis stream per coin, one entry per hour, the last ``retention`` kept."""

    def __init__(
        self, client: redis.Redis, prefix: str = KEY_PREFIX, retention: pd.Timedelta = RETENTION
    ) -> None:
        self.client = client
        self.prefix = prefix
        self.retention = retention

    def key(self, coin: str) -> str:
        return f"{self.prefix}:{coin}"

    def last_bar(self, coin: str) -> pd.Timestamp | None:
        newest = self.client.xrevrange(self.key(coin), count=1)
        return bar_time_of(newest[0][0]) if newest else None

    def add(self, coin: str, record: PredictionRecord) -> Result:
        """Append ``record`` unless its hour is already recorded; drop entries past retention.

        Redis refuses an entry ID that isn't newer than the stream's last one,
        atomically, so concurrent writers can't record an hour twice.
        """
        try:
            self.client.xadd(
                self.key(coin),
                {"record": record.to_json()},
                id=stream_id(record.bar_time),
                minid=stream_id(record.bar_time - self.retention),
                # Exact: approximate trimming (redis-py's default) only drops whole
                # internal nodes, so a stream this small would never be trimmed.
                approximate=False,
            )
        except redis.ResponseError as err:
            if "equal or smaller" in str(err):
                return "already_recorded"
            raise
        return "recorded"

    def read(self, coin: str, since: pd.Timestamp | None = None) -> list[PredictionRecord]:
        """Records from ``since`` (inclusive; default: all kept), oldest first."""
        start = stream_id(since) if since is not None else "-"
        entries = self.client.xrange(self.key(coin), min=start)
        return [PredictionRecord.from_json(fields[b"record"]) for _, fields in entries]


def enabled_from_env() -> bool:
    return os.environ.get(ENABLED_ENV, "").strip().lower() in ("1", "true", "yes")


class PredictionRecorder:
    """Records the served model's prediction for each fresh hour, once."""

    def __init__(
        self,
        log: PredictionLog,
        coin: str,
        freshness: Callable[[], Freshness],
        model: Callable[[], LoadedModel | None],
        clock: Callable[[], pd.Timestamp],
        metrics=None,
    ) -> None:
        self.log = log
        self.coin = coin
        self.freshness = freshness
        self.model = model
        self.clock = clock
        self.metrics = metrics

    def tick(self) -> Result:
        """Record the newest hour if it's fresh and not recorded yet; never raises."""
        try:
            result = self._tick()
        except redis.RedisError as err:
            logger.warning("Prediction log can't reach Redis: %s", err)
            result = "error"
        except Exception:
            logger.exception("Prediction log failed")
            result = "error"
        if self.metrics is not None:
            self.metrics.prediction_records.labels(result).inc()
        return result

    def _tick(self) -> Result:
        loaded = self.model()
        if loaded is None:
            return "no_model"
        live = self.freshness()
        if live.status != "fresh":
            return "no_features"
        last = self.log.last_bar(self.coin)
        if last is not None and last >= live.window.bar_time:
            return "already_recorded"
        record = PredictionRecord(live.window.bar_time, self.clock(), score(loaded, live))
        result = self.log.add(self.coin, record)
        if result == "recorded":
            logger.info(
                "Prediction log: recorded %s (%s)",
                record.bar_time.isoformat(),
                record.score.registry_version or record.score.model_version,
            )
        return result
