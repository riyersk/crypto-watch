# crypto-watch

Resilient ML model serving with dual-stream CI/CD.

A PyTorch LSTM classifies the cryptocurrency market regime (**bullish / bearish / flat**) from a live CoinGecko price stream. Code and model are released on independent, fully automated pipelines. Each passes its own gates in staging before reaching production, where new models are hot-swapped into the running service without a redeploy. A chaos and resilience suite gates every code release.

![Pipeline overview](docs/pipeline.png)

## Status

🚧 In development (CSC 519 DevOps course project). See the [project proposal](docs/project_proposal.md) for the full design and 4-week plan.

## Stack

FastAPI · PyTorch · MLflow · Feast (SQLite + Redis) · Docker / GHCR · Ansible · GitHub Actions · CML (GPU) · Prometheus + Grafana · k6

## Contributing

This repo follows Gitflow. Every change starts as an issue and lands through a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).
