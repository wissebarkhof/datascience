"""Predict on test set and calculate accuracy metrics."""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.features import add_features, get_feature_columns
from src.preprocessing import clean_text, merge_text_with_author
from src.model import TransformerWithFeatures

MODEL_NAME = "distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 128
BATCH_SIZE = 64


def run_inference(
    texts: list[str],
    features,
    model,
    tokenizer,
    device,
    batch_size: int = BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> tuple[list[int], list[float]]:
    """Batch inference → predictions and probabilities."""
    predictions = []
    probabilities = []
    total = len(texts)
    t0 = time.time()

    has_features = features is not None

    print(f"Running inference on {total:,} examples...")
    for batch_idx, i in enumerate(range(0, total, batch_size)):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        # Add features if model uses them
        if has_features:
            batch_features = torch.tensor(features[i : i + batch_size], dtype=torch.float32).to(
                device
            )
            enc["features"] = batch_features

        with torch.no_grad():
            logits = model(**enc).logits

        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        predictions.extend(preds.cpu().numpy().tolist())
        probabilities.extend(probs[:, 1].cpu().numpy().tolist())  # Prob of class 1 (cycling)

        done = min(i + batch_size, total)
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        remaining = (total - done) / rate if rate > 0 else 0
        mins, secs = divmod(int(remaining), 60)
        print(
            f"\r  Progress: {done:,}/{total:,} ({done * 100 // total}%) "
            f"| {rate:.0f} examples/s | ETA {mins}m{secs:02d}s",
            end="",
            flush=True,
        )

    elapsed = time.time() - t0
    mins, secs = divmod(int(elapsed), 60)
    print(f"\r  Inference complete: {total:,}/{total:,} (100%) | {mins}m{secs:02d}s          ")
    return predictions, probabilities


def calculate_metrics(y_true, y_pred, y_probs):
    """Calculate and print classification metrics."""
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)

    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # Precision, Recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1]
    )

    print(f"\nPer-class metrics:")
    print(f"  Class 0 (Not Cycling):")
    print(f"    Precision: {precision[0]:.4f}")
    print(f"    Recall:    {recall[0]:.4f}")
    print(f"    F1-Score:  {f1[0]:.4f}")
    print(f"    Support:   {support[0]}")

    print(f"\n  Class 1 (Cycling):")
    print(f"    Precision: {precision[1]:.4f}")
    print(f"    Recall:    {recall[1]:.4f}")
    print(f"    F1-Score:  {f1[1]:.4f}")
    print(f"    Support:   {support[1]}")

    # Macro and weighted averages
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro"
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted"
    )

    print(f"\nMacro Average:")
    print(f"  Precision: {precision_macro:.4f}")
    print(f"  Recall:    {recall_macro:.4f}")
    print(f"  F1-Score:  {f1_macro:.4f}")

    print(f"\nWeighted Average:")
    print(f"  Precision: {precision_weighted:.4f}")
    print(f"  Recall:    {recall_weighted:.4f}")
    print(f"  F1-Score:  {f1_weighted:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"                Not Cycling  Cycling")
    print(f"Actual Not Cyc  {cm[0][0]:11d}  {cm[0][1]:7d}")
    print(f"       Cycling  {cm[1][0]:11d}  {cm[1][1]:7d}")

    # Classification report
    print("\n" + "=" * 60)
    print("DETAILED CLASSIFICATION REPORT")
    print("=" * 60)
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Not Cycling", "Cycling"],
            digits=4,
        )
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "confusion_matrix": cm,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict on test set and calculate metrics")
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Path to model checkpoint directory",
    )
    parser.add_argument(
        "test_file",
        type=Path,
        help="Path to test set CSV file (must have 'text' and 'is_cycling' columns)",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default="is_cycling",
        help="Name of the label column (default: is_cycling)",
    )
    parser.add_argument(
        "--text-col",
        type=str,
        default="text",
        help="Name of the text column (default: text)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Batch size for inference (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save predictions CSV",
    )
    parser.add_argument(
        "--no-author",
        action="store_true",
        help="Exclude author handle and display name from text (default: include)",
    )
    parser.add_argument(
        "--extra-text-cols",
        type=str,
        nargs="*",
        default=["embed_description", "embed_title", "embed_url"],
        help="Additional text columns to merge (default: embed_description embed_title embed_url)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help=f"Maximum sequence length for tokenization (default: {DEFAULT_MAX_LENGTH})",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.checkpoint.exists():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.test_file.exists():
        parser.error(f"Test file not found: {args.test_file}")

    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    print(f"\nCheckpoint:       {args.checkpoint}")
    print(f"Test file:        {args.test_file}")
    print(f"Max length:       {args.max_length}")
    print(f"Extra text cols:  {args.extra_text_cols}")

    # Load test data
    print(f"\nLoading test data...")
    df = pd.read_csv(args.test_file)
    print(f"  Loaded {len(df):,} examples")

    if args.text_col not in df.columns:
        parser.error(f"Text column '{args.text_col}' not found in CSV")
    if args.label_col not in df.columns:
        parser.error(f"Label column '{args.label_col}' not found in CSV")

    # Check for missing values
    missing_text = df[args.text_col].isna().sum()
    missing_label = df[args.label_col].isna().sum()
    if missing_text > 0:
        print(f"  Warning: {missing_text} examples with missing text (will be cleaned)")
    if missing_label > 0:
        print(f"  Warning: {missing_label} examples with missing labels (will be excluded)")
        df = df[df[args.label_col].notna()]

    # Label distribution
    label_counts = df[args.label_col].value_counts().sort_index()
    print(f"\n  Label distribution:")
    for label, count in label_counts.items():
        label_name = "Cycling" if label == 1 else "Not Cycling"
        print(f"    {label_name} ({label}): {count:,} ({count / len(df) * 100:.1f}%)")

    # Merge text with author information (if available)
    print(f"\nPreprocessing text...")
    include_author = not args.no_author
    if include_author:
        print("  Including author information")
    else:
        print("  Excluding author information")
    text_cols = [args.text_col] + [c for c in args.extra_text_cols if c in df.columns]
    missing_extra = [c for c in args.extra_text_cols if c not in df.columns]
    if missing_extra:
        print(f"  Warning: extra text columns not found, skipping: {missing_extra}")
    df = merge_text_with_author(df, text_cols, include_author=include_author)

    # Clean merged text
    cleaned_texts = [clean_text(t) for t in df["merged_text"]]
    df["text_cleaned"] = cleaned_texts
    y_true = df[args.label_col].astype(int).tolist()

    # Extract features
    print(f"Extracting features...")
    # Drop any existing feature columns to avoid duplicates (matching train.py behaviour)
    existing_feature_cols = [col for col in get_feature_columns() if col in df.columns]
    if existing_feature_cols:
        df = df.drop(columns=existing_feature_cols)
    df = add_features(df, text_col="text_cleaned")
    feature_cols = get_feature_columns()
    features = df[feature_cols].astype(float).values
    print(f"  {len(feature_cols)} features extracted")

    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"  Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load config first to auto-detect num_features and avoid config_class=None crash
    config = AutoConfig.from_pretrained(str(args.checkpoint))
    num_features_saved = getattr(config, "num_features", 0)

    if num_features_saved > 0:
        model = TransformerWithFeatures.from_pretrained(
            str(args.checkpoint), config=config, num_features=num_features_saved
        )
        print(f"  Loaded model with {num_features_saved} features")
        use_features = True
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(args.checkpoint), config=config
        )
        print(f"  Loaded standard model (no features)")
        use_features = False
        features = None

    model.to(device)
    model.eval()
    print(f"  Model moved to {device}")

    # Run inference
    y_pred, y_probs = run_inference(
        cleaned_texts, features, model, tokenizer, device,
        batch_size=args.batch_size, max_length=args.max_length,
    )

    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_probs)

    # Save predictions if requested
    if args.output:
        print(f"\nSaving predictions to {args.output}...")
        df_out = df.copy()
        df_out["predicted_label"] = y_pred
        df_out["predicted_prob_cycling"] = y_probs
        df_out["correct"] = [true == pred for true, pred in zip(y_true, y_pred)]
        df_out.to_csv(args.output, index=False)
        print(f"  Saved {len(df_out):,} predictions")

        # Show some misclassified examples
        misclassified = df_out[~df_out["correct"]]
        if len(misclassified) > 0:
            print(f"\n  Misclassified: {len(misclassified):,} examples")
            print(f"  See {args.output} for details")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
