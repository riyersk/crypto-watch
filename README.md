# crypto-watch

[![ci-code](https://github.com/siyer5_ncstate/crypto-watch/actions/workflows/ci-code.yml/badge.svg?branch=develop)](https://github.com/siyer5_ncstate/crypto-watch/actions/workflows/ci-code.yml)

Resilient ML model serving with dual-stream CI/CD.

A PyTorch LSTM classifies the cryptocurrency market regime (**bullish / bearish / flat**) from a live CoinGecko price stream. Code and model are released on independent, fully automated pipelines. Each passes its own gates in staging before reaching production, where new models are hot-swapped into the running service without a redeploy. A chaos and resilience suite gates every code release.

![Pipeline overview](docs/pipeline.png)

## Status

🚧 In development (CSC 519 DevOps course project). See the [project proposal](docs/project_proposal.md) for the full design and 4-week plan.

## Stack

FastAPI · PyTorch · MLflow · Feast (SQLite + Redis) · Docker / GHCR · Ansible · GitHub Actions · CML (GPU) · Prometheus + Grafana · k6

## Local development

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv installs Python 3.12 automatically if needed.

```bash
uv sync                    # create .venv and install dependencies
uv run pytest              # run tests
uv run pytest --cov        # run tests with coverage (CI requires 80%)
uv run ruff check          # lint
uv run ruff format         # format
uv run uvicorn app.main:app --reload   # run the API at http://127.0.0.1:8000 (docs at /docs)
```

In VS Code, install the recommended extensions when prompted and select `.venv` as the Python interpreter.

## Data

All market data lands in an append-only **raw archive** in S3 (`s3://crypto-watch-457663127228/raw/`), partitioned by source, granularity, coin and date. Each row records when it was received, so any past state can be reproduced. The live streamer on the ops instance updates it every 5 minutes, filling any gaps after an outage, and keeps the online feature store current (see [docs/ops/archive.md](docs/ops/archive.md)); everything else reads it.

```bash
aws login --profile crypto-watch                                          # see docs/ops/aws.md
aws s3 sync s3://crypto-watch-457663127228/raw data/raw --profile crypto-watch
```

The original 90-day backfill (`data/raw/bitcoin_hourly_90d.parquet`) is also versioned with [DVC](https://dvc.org/): `uv run dvc pull` fetches it, and CI checks that every DVC-tracked file is in S3. To refetch it from CoinGecko, put your key in `.env` (copy `.env.example`) and run `uv run --env-file .env python -m streamer.backfill`.

## Feature store

`feature_store/` gives training and serving the same features from one code path:

- **Offline** (`feature_store.offline`): hourly bars and features computed from the raw archive. With `as_of`, only data received by then is used, so a training set, a backtest or a past online window can be rebuilt exactly. Training loads its data through it.
- **Online** (`feature_store.online`): Redis holds the latest window of raw feature rows per coin (24 hours × 7 features), with the hour it ends at and when it was written.
- **Materialize** (`feature_store.materialize`): computes the window ending at the newest completed hour with the offline code and writes it to Redis. If that hour has no full window (for example after an outage), nothing is written, so serving can tell the features are stale.

```bash
docker run -d --name redis -p 6379:6379 redis:8   # local Redis
uv run python -m feature_store.materialize --coin bitcoin   # REDIS_URL, default redis://localhost:6379/0
```

Parity tests (`feature_store/tests/test_parity.py`) check that the window served as of a past hour equals the window training built for that hour. Tests use `fakeredis`, so no Redis server is needed.

## Training (CPU)

```bash
uv run python -m model.dataset   # dataset size and class balance (hourly data in the raw archive)
uv run python -m model.train     # train, compare with baselines, save to artifacts/
uv run python -m model.train --as-of 2026-11-05T00:00Z   # only data received by then (reproducible)
```

Without `--as-of`, training pins it to the current time and records it, with the first and last bar used, in `artifacts/model.pt` and `metrics.json`, so any run can be rebuilt with `--as-of`. `model.train` prints test-period macro-F1, per-class precision/recall and a confusion matrix for the LSTM next to two baselines (always "flat", and repeating the last 6 hours' regime). The trained model, feature scaling, configs and metrics are saved to `artifacts/` (not committed).

## Docker

The image contains only the serving code and its locked dependencies (CPU-only PyTorch on Linux) and runs as a non-root user. The model isn't baked in: mount it (or, later, download it from MLflow) at `MODEL_PATH`, default `/models/model.pt`.

```bash
docker build -t crypto-watch .
docker run --rm -p 8000:8000 -v "$PWD/artifacts/model.pt:/models/model.pt:ro" crypto-watch
python3 scripts/smoke_test.py http://127.0.0.1:8000 --expect-model   # in another terminal
```

CI builds the image on every PR and smoke-tests it with the regression reference model mounted.

## Model regression gate

`model/regression/` holds a frozen 90-day data snapshot, a reference model trained on it, and its expected results. On every PR, the `model-regression` CI job runs that model through the current feature and serving code and fails if:

- test-period macro-F1 drops more than 0.01 below the recorded value, or
- recomputed feature windows or served probabilities differ from the saved ones (train/serve parity).

```bash
uv run python -m model.regression check   # score the reference with the current code
uv run pytest -m regression               # run the gate tests
```

If a change to the features or model is intentional, rebuild the reference in the same PR so the new baseline is reviewed with it:

```bash
uv run python -m model.regression build
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, app version, the loaded model's content hash (`null` if none), and live feature freshness |
| `POST /predict` | Regime and class probabilities for the latest completed hour (no body), or for a posted window |
| `GET /metrics` | Prometheus metrics |

The service loads the model from `$MODEL_PATH` (default `artifacts/model.pt`, created by `model.train`). Without a model it still starts, and `/predict` returns 503.

**Live predictions.** `POST /predict` with no body reads the latest feature window from Redis (`$REDIS_URL`, written by the streamer) and returns the regime for the hours after `bar_time`, the newest completed hour used. It returns 503 with a reason when Redis isn't configured or reachable, no window is stored, the newest hour closed more than 75 minutes ago (`$FEATURE_MAX_AGE_MINUTES`), or the stored features don't match the model. `/health` shows the same status under `features` (`fresh`, `stale`, `missing`, `unavailable` or `not_configured`).

**Posted windows.** `/predict` also takes the last `seq_len` hourly feature rows (24 by default), oldest first, each with the raw values of `return_1h, return_6h, volatility_24h, rsi_14, macd, macd_signal, volume_zscore`:

```json
{"features": [[0.001, 0.004, 0.006, 55.2, 0.0012, 0.0009, 0.4], "... 24 rows ..."]}
```

Interactive docs are at `/docs` when the server is running.

## Contributing

This repo follows Gitflow. Every change starts as an issue and lands through a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).
