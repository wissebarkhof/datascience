"""Update image_alt_text field from CSVs without overwriting labels."""

import csv
import sys
from pathlib import Path

# Add parent to path so we can import labeler modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labeler.db import get_db

CSV_FILES = [
    "data/cycling-2026-01-09.csv",
    "data/not-cycling-2026-01-09.csv",
    "data/excluded-2026-01-09.csv",
]


def add_column_if_not_exists():
    """Add image_alt_text column to database if it doesn't exist."""
    with get_db() as conn:
        try:
            conn.execute("ALTER TABLE posts ADD COLUMN image_alt_text TEXT")
            print("✓ Added image_alt_text column to database")
        except Exception as e:
            if "duplicate column name" in str(e).lower():
                print("✓ Column image_alt_text already exists")
            else:
                raise


def update_from_csv(csv_path: str):
    """Update image_alt_text field from CSV, matching by DID."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"✗ CSV not found: {csv_path}")
        return 0

    print(f"\nProcessing {csv_path.name}...")

    updated = 0
    not_found = 0
    skipped = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    with get_db() as conn:
        for i, row in enumerate(rows, 1):
            did = row.get("did")
            image_alt_text = row.get("imageAltText", "")

            if not did:
                skipped += 1
                continue

            # Check if post exists
            result = conn.execute(
                "SELECT id, image_alt_text FROM posts WHERE did = ?", (did,)
            ).fetchone()

            if not result:
                not_found += 1
                continue

            # Only update if the value is different (avoid unnecessary writes)
            current_alt_text = result["image_alt_text"] if result["image_alt_text"] else ""
            if current_alt_text != image_alt_text:
                conn.execute(
                    "UPDATE posts SET image_alt_text = ? WHERE did = ?",
                    (image_alt_text, did),
                )
                updated += 1

            # Progress indicator every 10k rows
            if i % 10000 == 0:
                print(f"  Processed {i:,}/{len(rows):,} rows...")

    print(f"  ✓ Updated: {updated:,}")
    print(f"  ⊘ Not found in DB: {not_found:,}")
    print(f"  ⊗ Skipped (no DID): {skipped:,}")

    return updated


def main():
    print("=" * 60)
    print("Update image_alt_text from CSVs")
    print("=" * 60)

    # Step 1: Add column if needed
    add_column_if_not_exists()

    # Step 2: Process each CSV
    total_updated = 0
    for csv_file in CSV_FILES:
        total_updated += update_from_csv(csv_file)

    print("\n" + "=" * 60)
    print(f"✓ Complete! Total updated: {total_updated:,}")
    print("=" * 60)

    # Verify database state
    with get_db() as conn:
        stats = conn.execute(
            """
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN image_alt_text IS NOT NULL AND image_alt_text != '' THEN 1 ELSE 0 END) as with_alt_text
            FROM posts
            """
        ).fetchone()

        print(f"\nDatabase stats:")
        print(f"  Total posts: {stats['total']:,}")
        print(f"  With alt text: {stats['with_alt_text']:,}")


if __name__ == "__main__":
    main()
