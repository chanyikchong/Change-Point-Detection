"""Result reporting and saving utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_results(df: pd.DataFrame, path: str | Path, fmt: str = "csv") -> None:
    """Save benchmark results to file.

    Args:
        df: Results DataFrame.
        path: Output file path.
        fmt: Format ('csv' or 'json').
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "csv":
        df.to_csv(path, index=False)
    elif fmt == "json":
        df.to_json(path, orient="records", indent=2)
    else:
        raise ValueError(f"Unknown format: {fmt}")


def print_summary(df: pd.DataFrame) -> str:
    """Generate a formatted summary table.

    Args:
        df: Results DataFrame from benchmark().

    Returns:
        Formatted string summary.
    """
    display_cols = ["detector", "dataset", "precision", "recall", "f1", "mean_delay", "covering"]
    cols = [c for c in display_cols if c in df.columns]
    summary = df[cols].copy()

    # Round numeric columns
    for col in summary.columns:
        if summary[col].dtype in ("float64", "float32"):
            summary[col] = summary[col].round(3)

    return summary.to_string(index=False)
