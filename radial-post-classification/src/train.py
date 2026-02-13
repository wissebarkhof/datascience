"""Train a text classification model for cycling post detection."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.features import add_features, get_feature_columns
from src.model import create_model
from src.preprocessing import clean_text, merge_text_with_author

warnings.filterwarnings("ignore")


class PostDataset(torch.utils.data.Dataset):
    """PyTorch dataset for post classification."""

    def __init__(self, encodings, labels, features=None):
        self.encodings = encodings
        self.labels = labels
        self.features = features

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.features is not None:
            item["features"] = torch.tensor(self.features[idx], dtype=torch.float32)

        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(eval_pred):
    """Compute evaluation metrics."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
    }


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_prepare_data(
    data_path: Path,
    label_col: str,
    text_col: str,
    extra_text_cols: list[str],
    balance: bool,
    val_size: float,
    seed: int,
    use_features: bool = False,
    sample: float = 1.0,
    include_author: bool = True,
) -> tuple:
    """Load and prepare training data."""
    print(f"\nLoading data from {data_path}...")
    df = pd.read_csv(data_path).sample(frac=sample, random_state=seed, axis=0)
    print(f"  Loaded {len(df):,} rows")

    # Select relevant columns
    feature_columns = [text_col] + extra_text_cols
    required_columns = feature_columns + [label_col]

    # Check required columns exist
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    # Keep required columns plus optional author columns
    columns_to_keep = required_columns.copy()
    if "author_handle" in df.columns:
        columns_to_keep.append("author_handle")
    if "author_display_name" in df.columns:
        columns_to_keep.append("author_display_name")

    df = df[columns_to_keep]

    # Merge text columns with author information (if available)
    if include_author:
        print("  Merging text columns (with author info)...")
    else:
        print("  Merging text columns (without author info)...")
    df = merge_text_with_author(df, feature_columns, include_author=include_author)

    # Clean text
    print("  Cleaning text...")
    df["text_cleaned"] = df["merged_text"].apply(clean_text)

    # Add engineered features (if enabled)
    if use_features:
        print("  Extracting features...")
        # Drop any existing feature columns to avoid duplicates
        existing_feature_cols = [col for col in get_feature_columns() if col in df.columns]
        if existing_feature_cols:
            print(f"  Dropping {len(existing_feature_cols)} existing feature columns...")
            df = df.drop(columns=existing_feature_cols)
        df = add_features(df, text_col="text_cleaned")

    # Check label distribution
    print(f"\n  Original label distribution:")
    label_counts = df[label_col].value_counts().sort_index()
    for label, count in label_counts.items():
        print(f"    {label}: {count:,} ({count / len(df) * 100:.1f}%)")

    # Balance classes if requested
    if balance:
        print("\n  Balancing classes...")
        df_negative = df[df[label_col] == 0]
        df_positive = df[df[label_col] == 1]
        n_samples = min(len(df_negative), len(df_positive))

        df_negative_sampled = df_negative.sample(n=n_samples, random_state=seed)
        df_positive_sampled = df_positive.sample(n=n_samples, random_state=seed)

        df = pd.concat([df_negative_sampled, df_positive_sampled])
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

        print(f"    Balanced to {len(df):,} samples ({n_samples:,} per class)")

    # Split data
    X = df["text_cleaned"].values
    y = df[label_col].values

    # Get feature columns (if features enabled)
    if use_features:
        feature_cols = get_feature_columns()
        # Convert all features to numeric (bool -> int, etc.)
        features = df[feature_cols].astype(float).values
        print(f"    Features: {len(feature_cols)} columns")
    else:
        features = None
        print(f"    Features: disabled (text-only model)")

    print(f"\n  Splitting data (val={val_size})...")
    if use_features:
        X_train, X_val, y_train, y_val, features_train, features_val = train_test_split(
            X, y, features, test_size=val_size, random_state=seed, stratify=y
        )
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_size, random_state=seed, stratify=y
        )
        features_train, features_val = None, None

    print(f"    Training:   {len(X_train):,} samples")
    print(f"    Validation: {len(X_val):,} samples")

    return df, X_train, X_val, y_train, y_val, features_train, features_val


def tokenize_data(tokenizer, texts: np.ndarray, max_length: int):
    """Tokenize text data."""
    return tokenizer(
        texts.tolist(),
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train a text classification model for cycling post detection"
    )

    # Data arguments
    parser.add_argument(
        "--train-file",
        type=Path,
        required=True,
        help="Path to training CSV file",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default="is_cycling",
        help="Name of label column (default: is_cycling)",
    )
    parser.add_argument(
        "--text-col",
        type=str,
        default="text",
        help="Name of primary text column (default: text)",
    )
    parser.add_argument(
        "--extra-text-cols",
        type=str,
        nargs="*",
        default=["embed_description", "embed_title", "embed_url"],
        help="Additional text columns to merge (default: embed_description embed_title embed_url)",
    )
    parser.add_argument(
        "--balance",
        action="store_true",
        help="Balance classes by downsampling majority class",
    )
    parser.add_argument(
        "--no-author",
        action="store_true",
        help="Exclude author handle and display name from text (default: include)",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.1,
        help="Fraction of data for validation (default: 0.1)",
    )

    # Model arguments
    parser.add_argument(
        "--model-name",
        type=str,
        default="distilbert-base-uncased",
        help="Pretrained model name (default: distilbert-base-uncased)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length (default: 128)",
    )

    # Training arguments
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./results"),
        help="Output directory for model checkpoints (default: ./results)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Training batch size (default: 20)",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
        help="Evaluation batch size (default: 32)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay (default: 0.01)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=500,
        help="Number of warmup steps (default: 500)",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1)",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=3,
        help="Early stopping patience in epochs (default: 3)",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=50,
        help="Log every N steps (default: 50)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--use-features",
        action="store_true",
        help="Use engineered features in addition to text (default: False)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.train_file.exists():
        parser.error(f"Training file not found: {args.train_file}")

    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Train file:  {args.train_file}")
    print(f"  Model:       {args.model_name}")
    print(f"  Output dir:  {args.output_dir}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  Max length:  {args.max_length}")
    print(f"  Balance:     {args.balance}")

    # Set seeds
    set_seed(args.seed)

    # Device setup
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"\nDevice: MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\nDevice: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print(f"\nDevice: CPU")

    # Load and prepare data
    df, X_train, X_val, y_train, y_val, features_train, features_val = load_and_prepare_data(
        args.train_file,
        args.label_col,
        args.text_col,
        args.extra_text_cols,
        args.balance,
        args.val_size,
        args.seed,
        use_features=args.use_features,
        include_author=not args.no_author,
    )

    # Determine number of features
    if args.use_features and features_train is not None:
        num_features = features_train.shape[1]
        print(f"\n  Using {num_features} engineered features")
    else:
        num_features = 0
        print(f"\n  Text-only model (no engineered features)")

    # Load tokenizer and model
    print(f"\nLoading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = create_model(args.model_name, num_features=num_features)
    model = model.to(device)
    print(f"  Model loaded and moved to {device}")

    # Tokenize data
    print(f"\nTokenizing data (max_length={args.max_length})...")
    train_encodings = tokenize_data(tokenizer, X_train, args.max_length)
    val_encodings = tokenize_data(tokenizer, X_val, args.max_length)

    # Create datasets
    train_dataset = PostDataset(train_encodings, y_train, features_train)
    val_dataset = PostDataset(val_encodings, y_val, features_val)
    print(f"  Created datasets: {len(train_dataset):,} train, {len(val_dataset):,} val")

    # Training arguments
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        learning_rate=args.learning_rate,
        logging_dir=str(args.output_dir / "logs"),
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        seed=args.seed,
        fp16=False,
    )

    # Early stopping
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_threshold=0.001,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[early_stopping],
    )

    print(f"\n{'=' * 60}")
    print("STARTING TRAINING")
    print(f"{'=' * 60}\n")

    # Train
    trainer.train()

    print(f"\n{'=' * 60}")
    print("TRAINING COMPLETE")
    print(f"{'=' * 60}")

    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    val_results = trainer.evaluate()
    print(f"  Validation results:")
    for key, value in val_results.items():
        if key.startswith("eval_"):
            print(f"    {key[5:]}: {value:.4f}")

    # Save final model
    final_output = args.output_dir / "final"
    trainer.save_model(str(final_output))
    tokenizer.save_pretrained(str(final_output))
    print(f"\nFinal model saved to: {final_output}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
