#!/usr/bin/env python
"""Compare results across multiple experiments."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def load_predictions(experiment_dir: Path):
    """Load predictions from an experiment."""
    pred_file = experiment_dir / "predictions.csv"
    if not pred_file.exists():
        return None

    df = pd.read_csv(pred_file)
    return df


def calculate_metrics(df: pd.DataFrame, label_col: str = "current_label"):
    """Calculate metrics from predictions."""
    y_true = df[label_col]
    y_pred = df["predicted_label"]

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted"
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total": len(df),
        "correct": (y_true == y_pred).sum(),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare experiment results")
    parser.add_argument(
        "experiments",
        nargs="+",
        type=Path,
        help="Experiment directories to compare",
    )
    parser.add_argument(
        "--label-col",
        default="current_label",
        help="Label column name (default: current_label)",
    )

    args = parser.parse_args()

    results = []
    for exp_dir in args.experiments:
        if not exp_dir.exists():
            print(f"Warning: {exp_dir} does not exist, skipping...")
            continue

        df = load_predictions(exp_dir)
        if df is None:
            print(f"Warning: No predictions found in {exp_dir}, skipping...")
            continue

        metrics = calculate_metrics(df, args.label_col)
        metrics["experiment"] = exp_dir.name

        results.append(metrics)

    if not results:
        print("No valid experiments found!")
        return

    # Create comparison table
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("f1", ascending=False)

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPARISON")
    print("=" * 80)
    print()
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    # Show best performer
    best = results_df.iloc[0]
    print(f"🏆 Best: {best['experiment']} (F1: {best['f1']:.4f})")

    # Show improvements over baseline
    if len(results_df) > 1:
        baseline = results_df.iloc[-1]  # Assume last is baseline
        print(f"\nComparison to {baseline['experiment']}:")
        for _, row in results_df.iterrows():
            if row["experiment"] == baseline["experiment"]:
                continue
            f1_diff = row["f1"] - baseline["f1"]
            acc_diff = row["accuracy"] - baseline["accuracy"]
            sign = "+" if f1_diff > 0 else ""
            print(f"  {row['experiment']:20s}: F1 {sign}{f1_diff:.4f}, Acc {sign}{acc_diff:.4f}")


if __name__ == "__main__":
    main()
