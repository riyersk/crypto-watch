"""Write a training run's results as Markdown, for a GitHub Actions job summary.

    python3 scripts/training_summary.py artifacts >> "$GITHUB_STEP_SUMMARY"

Reads metrics.json (and mlflow.json, if the run was tracked) from the
directory model.train saved to. Standard library only.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REGIMES = ("bearish", "flat", "bullish")


def row(name: str, m: dict) -> str:
    per_class = " | ".join(
        f"{m['per_class'][r]['precision']:.2f} / {m['per_class'][r]['recall']:.2f}" for r in REGIMES
    )
    return f"| {name} | {m['macro_f1']:.3f} | {m['accuracy']:.3f} | {per_class} |"


def summary(output_dir: Path, ui_url: str) -> str:
    saved = json.loads((output_dir / "metrics.json").read_text())
    metrics, data = saved["metrics"], saved.get("data") or {}
    lines = ["## Training results", ""]
    if data.get("as_of"):
        lines.append(
            f"Data: raw archive as of `{data['as_of']}`, bars {data['first_bar']} to "
            f"{data['last_bar']}."
        )
    lines += [
        f"Test period {metrics['test_period'][0]} to {metrics['test_period'][1]}; "
        f"samples {metrics['samples']}; {metrics['epochs_trained']} epochs.",
        "",
        "| | macro-F1 | accuracy | " + " | ".join(f"{r} P / R" for r in REGIMES) + " |",
        "|---|---|---|" + "---|" * len(REGIMES),
        row("**model**", metrics["model"]),
        *(row(name, m) for name, m in metrics["baselines"].items()),
    ]

    tracked_path = output_dir / "mlflow.json"
    if tracked_path.exists():
        tracked = json.loads(tracked_path.read_text())
        verdict = "passed" if tracked["gate_passed"] else "**failed**"
        link = f"{ui_url}/#/experiments/{tracked['experiment_id']}/runs/{tracked['run_id']}"
        lines += ["", f"Evaluation gate {verdict}: {tracked['gate_detail']}."]
        if tracked["model_version"]:
            lines.append(
                f"Registered `crypto-watch-regime` version **{tracked['model_version']}**."
            )
        lines.append(f"MLflow run [`{tracked['run_id']}`]({link}) (open the SSH tunnel first).")
    else:
        lines += ["", "Not tracked in MLflow."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--ui-url",
        default=os.environ.get("MLFLOW_UI_URL", "http://localhost:5001"),
        help="where you open the MLflow UI (default: the SSH tunnel)",
    )
    args = parser.parse_args(argv)
    sys.stdout.write(summary(args.output_dir, args.ui_url.rstrip("/")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
