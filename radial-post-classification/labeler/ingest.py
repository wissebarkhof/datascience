"""CLI: Ingest CSV into SQLite and run model inference on all posts.

Automatically handles all CSV columns defined in CSV_TO_DB mapping,
including: text, metadata, engagement metrics, embed fields, and image_alt_text.
"""

import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from labeler.db import DB_PATH, CSV_TO_DB, DB_COLUMNS, init_db, get_db
from src.preprocessing import extract_url_tokens, clean_text

CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "results" / "checkpoint-2487"
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 64


def run_inference(texts: list[str], model, tokenizer, device) -> list[dict]:
    """Batch inference → list of {confidence, pred_cycling, predicted_label}."""
    results = []
    total = len(texts)
    t0 = time.time()

    for batch_idx, i in enumerate(range(0, total, BATCH_SIZE)):
        batch = texts[i : i + BATCH_SIZE]
        enc = tokenizer(
            batch, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        confidence, preds = probs.max(dim=-1)
        pred_cycling = probs[:, 1]

        for j in range(len(batch)):
            results.append(
                {
                    "model_confidence": round(confidence[j].item(), 6),
                    "model_pred_cycling": round(pred_cycling[j].item(), 6),
                    "model_predicted_label": preds[j].item(),
                }
            )

        done = min(i + BATCH_SIZE, total)
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        remaining = (total - done) / rate if rate > 0 else 0
        mins, secs = divmod(int(remaining), 60)
        print(
            f"\r  Inference: {done:,}/{total:,} ({done * 100 // total}%) "
            f"| {rate:.0f} posts/s | ETA {mins}m{secs:02d}s",
            end="", flush=True,
        )

    elapsed = time.time() - t0
    mins, secs = divmod(int(elapsed), 60)
    print(f"\r  Inference: {total:,}/{total:,} (100%) | done in {mins}m{secs:02d}s          ")
    return results


def status(csv_path: Path):
    """Print pre-flight status: what exists, what's missing, what will happen."""
    print("=== Ingestion Status ===\n")

    # CSV
    if csv_path.exists():
        size_mb = csv_path.stat().st_size / (1024 * 1024)
        with open(csv_path) as f:
            row_count = sum(1 for _ in f) - 1
        print(f"  CSV:        {csv_path}")
        print(f"              {row_count:,} rows, {size_mb:.1f} MB")
    else:
        print(f"  CSV:        MISSING — {csv_path}")

    # Checkpoint
    model_file = CHECKPOINT_PATH / "model.safetensors"
    if model_file.exists():
        size_mb = model_file.stat().st_size / (1024 * 1024)
        print(f"  Checkpoint: {CHECKPOINT_PATH}")
        print(f"              model.safetensors ({size_mb:.0f} MB)")
    else:
        print(f"  Checkpoint: MISSING — {CHECKPOINT_PATH}")

    # Device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"  Device:     {device}")

    # Database
    if DB_PATH.exists():
        import sqlite3
        conn = sqlite3.connect(str(DB_PATH))
        try:
            count = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
            reviewed = conn.execute("SELECT COUNT(*) FROM posts WHERE is_reviewed = 1").fetchone()[0]
            print(f"  Database:   {DB_PATH}")
            print(f"              {count:,} posts, {reviewed:,} reviewed")
        except sqlite3.OperationalError:
            print(f"  Database:   {DB_PATH} (exists but no posts table)")
        finally:
            conn.close()
    else:
        print(f"  Database:   not yet created")
        print(f"              will be created at {DB_PATH}")

    # Estimate
    if csv_path.exists():
        print(f"\n  Ready to ingest. Run:")
        print(f"    python -m labeler.ingest --run {csv_path}")
        batches = (row_count + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"    ({batches} batches of {BATCH_SIZE} on {device})")


def main(csv_path: Path):
    print(f"Reading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  {len(df)} rows, {len(df.columns)} columns")

    # Rename columns to snake_case
    df = df.rename(columns=CSV_TO_DB)

    print("Initializing database...")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    init_db()

    # Check which at_uris already exist
    with get_db() as conn:
        existing_uris = set(
            r[0] for r in conn.execute("SELECT at_uri FROM posts").fetchall()
        )
    new_count = sum(1 for uri in df["at_uri"] if uri not in existing_uris)
    update_count = sum(1 for uri in df["at_uri"] if uri in existing_uris)
    print(f"  {new_count:,} new, {update_count:,} existing (will overwrite)")

    # Prepare cleaned text for inference
    print("Cleaning text for inference...")
    cleaned = [clean_text(t) for t in df["text"]]

    # Load model
    print(f"Loading model from {CHECKPOINT_PATH}")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(str(CHECKPOINT_PATH))
    model.to(device)
    model.eval()

    # Run inference
    print("Running inference...")
    inference_results = run_inference(cleaned, model, tokenizer, device)

    # Upsert into DB
    print("Upserting into database...")
    extra_cols = [
        "model_confidence",
        "model_pred_cycling",
        "model_predicted_label",
        "original_label",
        "current_label",
    ]
    all_cols = DB_COLUMNS + extra_cols
    col_names = ", ".join(all_cols)
    placeholders = ", ".join(["?"] * len(all_cols))
    # On conflict, overwrite CSV columns + model output, but preserve current_label and review state
    # This ensures new data (like image_alt_text) gets updated while respecting manual labels
    update_set = ", ".join(
        f"{c} = excluded.{c}"
        for c in DB_COLUMNS + ["model_confidence", "model_pred_cycling", "model_predicted_label", "original_label"]
        if c != "at_uri"
    )

    inserted = 0
    updated = 0
    with get_db() as conn:
        for idx, row in df.iterrows():
            inf = inference_results[idx]
            values = [row.get(c) for c in DB_COLUMNS]
            values = [v.item() if hasattr(v, "item") else v for v in values]
            values = [None if pd.isna(v) else v for v in values]
            label = int(row["is_cycling"]) if not pd.isna(row["is_cycling"]) else 0
            values.extend([
                inf["model_confidence"],
                inf["model_pred_cycling"],
                inf["model_predicted_label"],
                label,
                label,
            ])

            is_existing = row["at_uri"] in existing_uris
            conn.execute(
                f"""INSERT INTO posts ({col_names}) VALUES ({placeholders})
                    ON CONFLICT(at_uri) DO UPDATE SET {update_set}""",
                values,
            )
            if is_existing:
                updated += 1
            else:
                inserted += 1

        print(f"  Inserted {inserted:,}, updated {updated:,}")

    print("Done!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ingest CSV into labeler database")
    parser.add_argument("csv", nargs="?", type=Path, help="Path to CSV file to ingest")
    parser.add_argument("--run", action="store_true", help="Actually run ingestion (default: show status)")
    args = parser.parse_args()

    if not args.csv:
        parser.error("Please provide a CSV file path, e.g.: python -m labeler.ingest data/train-set.csv")

    if args.run:
        main(args.csv)
    else:
        status(args.csv)
