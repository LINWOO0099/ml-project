"""Utility helpers for a simple linear-regression workflow."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple


def parse_csv(path: str | Path) -> Tuple[List[float], List[float]]:
    """
    Load a 2-column CSV (x,y) into numeric lists.

    The file may optionally contain a header row.
    """
    rows = Path(path).read_text(encoding="utf-8").strip().splitlines()
    if not rows:
        raise ValueError("Dataset is empty.")

    xs: List[float] = []
    ys: List[float] = []

    for line in rows:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid row: {line!r}. Expected 2 columns.")
        try:
            x = float(parts[0])
            y = float(parts[1])
        except ValueError:
            if line == rows[0]:
                # Header row; skip only the first non-numeric row.
                continue
            raise ValueError(f"Invalid numeric values in row: {line!r}")
        xs.append(x)
        ys.append(y)

    if not xs:
        raise ValueError("No numeric data rows were found.")

    return xs, ys


def fit_linear_regression(xs: List[float], ys: List[float]) -> Tuple[float, float]:
    """Return slope and intercept using the ordinary least squares formula."""
    if len(xs) != len(ys):
        raise ValueError("Feature and target lengths do not match.")
    if len(xs) < 2:
        raise ValueError("At least two rows are required for training.")

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)

    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    denominator = sum((x - x_mean) ** 2 for x in xs)

    if denominator == 0:
        raise ValueError("All x values are identical; slope is undefined.")

    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    return slope, intercept


def predict_value(x: float, slope: float, intercept: float) -> float:
    """Predict y for a single numeric input x."""
    return slope * x + intercept
