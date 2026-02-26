"""Train a simple linear regression model from a 2-column CSV file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import fit_linear_regression, parse_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a linear regression model.")
    parser.add_argument("--data", required=True, help="Path to CSV file with x,y columns.")
    parser.add_argument(
        "--model-out",
        default="model.json",
        help="Path to save the trained model JSON (default: model.json).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    xs, ys = parse_csv(args.data)
    slope, intercept = fit_linear_regression(xs, ys)

    model = {
        "slope": slope,
        "intercept": intercept,
        "training_rows": len(xs),
    }

    Path(args.model_out).write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Saved model to {args.model_out}")
    print(f"slope={slope:.6f}, intercept={intercept:.6f}")


if __name__ == "__main__":
    main()
