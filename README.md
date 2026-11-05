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
uv run ruff check          # lint
uv run ruff format         # format
uv run uvicorn app.main:app --reload   # run the API at http://127.0.0.1:8000 (docs at /docs)
```

In VS Code, install the recommended extensions when prompted and select `.venv` as the Python interpreter.

## Data

Historical prices come from the free CoinGecko Demo API. Put your key in `.env` (copy `.env.example`), then:

```bash
uv run --env-file .env python -m streamer.backfill   # 90 days of hourly bitcoin data → data/raw/
```

A separate job archives 5-minute data every 12 hours on the ops instance, since CoinGecko only serves 5-minute granularity for the most recent day. See [docs/ops/archive.md](docs/ops/archive.md).

Data files are versioned with [DVC](https://dvc.org/), not Git: Git tracks the small `*.dvc` pointer files, and `dvc pull` fetches the data once a DVC remote is configured.

## Training (CPU)

```bash
uv run python -m model.dataset   # dataset size and class balance
uv run python -m model.train     # train, compare with baselines, save to artifacts/
```

`model.train` prints test-period macro-F1, per-class precision/recall and a confusion matrix for the LSTM next to two baselines (always "flat", and repeating the last 6 hours' regime). The trained model, feature scaling, configs and metrics are saved to `artifacts/` (not committed).

## Contributing

This repo follows Gitflow. Every change starts as an issue and lands through a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).
