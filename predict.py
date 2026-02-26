"""Run inference with a saved linear regression model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import predict_value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict with a linear regression model.")
    parser.add_argument("--model", default="model.json", help="Path to model JSON.")
    parser.add_argument("--x", required=True, type=float, help="Input feature value.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model = json.loads(Path(args.model).read_text(encoding="utf-8"))

    if "slope" not in model or "intercept" not in model:
        raise ValueError("Model file must contain 'slope' and 'intercept'.")

    y = predict_value(args.x, float(model["slope"]), float(model["intercept"]))
    print(f"prediction={y:.6f}")


if __name__ == "__main__":
    main()
