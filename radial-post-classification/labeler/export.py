"""Export train and test sets from the database, filtering out unsure examples.

Exports all post columns including: text, metadata, engagement metrics, embed fields,
image_alt_text, model predictions, and labeling state.
"""

import argparse
from pathlib import Path

import pandas as pd

from labeler.db import get_db, get_stats


def export_train_test_split(train_path: Path, test_path: Path, filter_test_authors: bool = False):
    """
    Export train and test sets from database.

    - Test set: All hard test set examples (in_hard_test_set=1) that are not unsure
    - Train set: All other examples (in_hard_test_set=0) that are not unsure
    - If filter_test_authors=True, remove train examples whose author_handle appears in the test set
    """
    print("Exporting train and test sets...")
    print(f"  Filtering out unsure examples (is_unsure=1)")
    if filter_test_authors:
        print(f"  Filtering out train authors that appear in the test set")

    with get_db() as conn:
        # Export test set (hard test set, not unsure)
        test_rows = conn.execute(
            """SELECT * FROM posts
               WHERE in_hard_test_set = 1
               AND is_unsure = 0
               ORDER BY id"""
        ).fetchall()
        test_df = pd.DataFrame([dict(r) for r in test_rows])

        # Export train set (not hard test set, not unsure)
        train_rows = conn.execute(
            """SELECT * FROM posts
               WHERE in_hard_test_set = 0
               AND is_unsure = 0
               ORDER BY id"""
        ).fetchall()
        train_df = pd.DataFrame([dict(r) for r in train_rows])

    if filter_test_authors and len(test_df) > 0 and "author_handle" in test_df.columns:
        test_authors = set(test_df["author_handle"].dropna())
        before = len(train_df)
        train_df = train_df[~train_df["author_handle"].isin(test_authors)]
        removed = before - len(train_df)
        print(f"  Removed {removed:,} train examples from {len(test_authors):,} test authors")

    # Show statistics
    print(f"\n{'=' * 60}")
    print("TRAIN SET")
    print(f"{'=' * 60}")
    print(f"  Total samples: {len(train_df):,}")

    if len(train_df) > 0 and "current_label" in train_df.columns:
        label_counts = train_df["current_label"].value_counts().sort_index()
        for label, count in label_counts.items():
            label_name = "Cycling" if label == 1 else "Not Cycling"
            print(f"    {label_name}: {count:,} ({count / len(train_df) * 100:.1f}%)")

    print(f"\n{'=' * 60}")
    print("TEST SET (Hard Test Set)")
    print(f"{'=' * 60}")
    print(f"  Total samples: {len(test_df):,}")

    if len(test_df) > 0 and "current_label" in test_df.columns:
        label_counts = test_df["current_label"].value_counts().sort_index()
        for label, count in label_counts.items():
            label_name = "Cycling" if label == 1 else "Not Cycling"
            print(f"    {label_name}: {count:,} ({count / len(test_df) * 100:.1f}%)")

    # Save files
    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n{'=' * 60}")
    print("EXPORT COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Train file: {train_path}")
    print(f"    {len(train_df):,} rows, {len(train_df.columns)} columns")
    print(f"\n  Test file:  {test_path}")
    print(f"    {len(test_df):,} rows, {len(test_df.columns)} columns")

    # Show database summary
    stats = get_stats()
    print(f"\n{'=' * 60}")
    print("DATABASE SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total posts:     {stats['total']:,}")
    print(f"  Reviewed:        {stats['reviewed']:,}")
    print(f"  Unsure:          {stats['unsure']:,} (filtered out)")
    print(f"  Hard test set:   {stats['hard_set']:,}")
    print(f"  Corrections:     {stats['corrections']:,}")
    print(f"  Label cycling:   {stats['label_cycling']:,}")
    print(f"  Label not cyc:   {stats['label_not_cycling']:,}")

    # Calculate what was exported
    total_exported = len(train_df) + len(test_df)
    total_filtered = stats['total'] - total_exported
    print(f"\n  Exported:        {total_exported:,}")
    print(f"  Filtered out:    {total_filtered:,} (unsure + other)")


def main():
    parser = argparse.ArgumentParser(
        description="Export train and test sets from labeler database"
    )
    parser.add_argument(
        "train_output",
        type=Path,
        help="Output path for train set CSV",
    )
    parser.add_argument(
        "test_output",
        type=Path,
        help="Output path for test set CSV",
    )

    parser.add_argument(
        "--filter-test-authors",
        action="store_true",
        help="Exclude train examples whose author appears in the hard test set",
    )

    args = parser.parse_args()

    export_train_test_split(args.train_output, args.test_output, args.filter_test_authors)


if __name__ == "__main__":
    main()
