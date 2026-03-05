"""Isolation Forest Monitor

Built with OpenClaw for karthik765.
"""
from __future__ import annotations

import argparse
import pathlib
from typing import Tuple

import pandas as pd
from sklearn.ensemble import IsolationForest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an Isolation Forest on baseline readings and flag anomalies."
    )
    parser.add_argument(
        "data",
        type=pathlib.Path,
        help="Path to a CSV file with 'timestamp' and 'reading' columns.",
    )
    parser.add_argument(
        "--baseline-ratio",
        type=float,
        default=0.7,
        help="Fraction of chronological data used for baseline training (default: 0.7).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Expected anomaly ratio passed to IsolationForest (default: 0.05).",
    )
    parser.add_argument(
        "--export",
        type=pathlib.Path,
        default=None,
        help="Optional path to export detected anomalies as CSV.",
    )
    return parser.parse_args()


def load_series(csv_path: pathlib.Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path)
    expected = {"timestamp", "reading"}
    if not expected.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {expected}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps detected")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def train_iforest(series: pd.Series, contamination: float) -> IsolationForest:
    model = IsolationForest(
        contamination=contamination,
        n_estimators=150,
        random_state=42,
    )
    model.fit(series.to_frame())
    return model


def detect(model: IsolationForest, series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    scores = model.decision_function(series.to_frame())
    preds = model.predict(series.to_frame())
    return pd.Series(scores, index=series.index), pd.Series(preds == -1, index=series.index)


def main() -> None:
    args = parse_args()
    df = load_series(args.data)
    cutoff = max(1, int(len(df) * args.baseline_ratio))
    baseline = df.loc[: cutoff - 1, "reading"]
    monitor_segment = df["reading"]

    model = train_iforest(baseline, args.contamination)
    scores, anomalies = detect(model, monitor_segment)

    df = df.copy()
    df["anomaly_score"] = scores
    df["is_anomaly"] = anomalies

    flagged = df[df["is_anomaly"]]
    if flagged.empty:
        print("No anomalies detected. Baseline appears stable.")
    else:
        print("Detected anomalies:")
        for row in flagged.itertuples(index=False):
            print(
                f" - {row.timestamp.isoformat()} :: reading={row.reading:.2f} :: score={row.anomaly_score:.4f}"
            )

    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        flagged.to_csv(args.export, index=False)
        print(f"Anomalies exported to {args.export}")


if __name__ == "__main__":
    main()
