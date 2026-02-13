"""SQLite schema, connection, and query functions for the labeler."""

import sqlite3
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "labeler.db"

# CSV column name → snake_case DB column name
CSV_TO_DB = {
    "is_cycling": "is_cycling",
    "atUri": "at_uri",
    "did": "did",
    "authorHandle": "author_handle",
    "authorDisplayName": "author_display_name",
    "authorCreatedAt": "author_created_at",
    "createdAt": "created_at",
    "indexedAt": "indexed_at",
    "text": "text",
    "textLength": "text_length",
    "lang": "lang",
    "likeCount": "like_count",
    "repostCount": "repost_count",
    "replyCount": "reply_count",
    "quoteCount": "quote_count",
    "hasImages": "has_images",
    "imageCount": "image_count",
    "hasExternalLink": "has_external_link",
    "hasQuote": "has_quote",
    "isReply": "is_reply",
    "embedType": "embed_type",
    "embedTitle": "embed_title",
    "embedDescription": "embed_description",
    "embedUrl": "embed_url",
    "imageAltText": "image_alt_text",
    "links": "links",
    "mentions": "mentions",
    "hashtags": "hashtags",
}

DB_COLUMNS = list(CSV_TO_DB.values())

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY,
    -- CSV columns (snake_cased)
    is_cycling INTEGER,
    at_uri TEXT UNIQUE,
    did TEXT,
    author_handle TEXT,
    author_display_name TEXT,
    author_created_at TEXT,
    created_at TEXT,
    indexed_at TEXT,
    text TEXT,
    text_length INTEGER,
    lang TEXT,
    like_count INTEGER,
    repost_count INTEGER,
    reply_count INTEGER,
    quote_count INTEGER,
    has_images INTEGER,
    image_count INTEGER,
    has_external_link INTEGER,
    has_quote INTEGER,
    is_reply INTEGER,
    embed_type TEXT,
    embed_title TEXT,
    embed_description TEXT,
    embed_url TEXT,
    image_alt_text TEXT,
    links TEXT,
    mentions TEXT,
    hashtags TEXT,
    -- Model output
    model_confidence REAL,
    model_pred_cycling REAL,
    model_predicted_label INTEGER,
    -- Labeling state
    original_label INTEGER,
    current_label INTEGER,
    is_reviewed INTEGER DEFAULT 0,
    is_unsure INTEGER DEFAULT 0,
    in_hard_test_set INTEGER DEFAULT 0,
    review_note TEXT,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS label_history (
    id INTEGER PRIMARY KEY,
    post_id INTEGER REFERENCES posts(id),
    old_label INTEGER,
    new_label INTEGER,
    note TEXT,
    changed_at TEXT DEFAULT (datetime('now'))
);

"""

MIGRATIONS = [
    "ALTER TABLE posts ADD COLUMN is_unsure INTEGER DEFAULT 0",
    "ALTER TABLE posts ADD COLUMN image_alt_text TEXT",
]

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_model_confidence ON posts(model_confidence);
CREATE INDEX IF NOT EXISTS idx_lang ON posts(lang);
CREATE INDEX IF NOT EXISTS idx_current_label ON posts(current_label);
CREATE INDEX IF NOT EXISTS idx_is_reviewed ON posts(is_reviewed);
CREATE INDEX IF NOT EXISTS idx_in_hard_test_set ON posts(in_hard_test_set);
CREATE INDEX IF NOT EXISTS idx_is_unsure ON posts(is_unsure);
CREATE INDEX IF NOT EXISTS idx_confidence_reviewed ON posts(model_confidence, is_reviewed);
"""


@contextmanager
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        conn.executescript(SCHEMA)
        for sql in MIGRATIONS:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # column already exists
        conn.executescript(INDEXES)


def get_stats():
    with get_db() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*) as total,
                SUM(is_reviewed) as reviewed,
                SUM(in_hard_test_set) as hard_set,
                SUM(CASE WHEN current_label != original_label THEN 1 ELSE 0 END) as corrections,
                SUM(is_unsure) as unsure,
                SUM(CASE WHEN current_label = 1 THEN 1 ELSE 0 END) as label_cycling,
                SUM(CASE WHEN current_label = 0 THEN 1 ELSE 0 END) as label_not_cycling
            FROM posts
        """).fetchone()
        return dict(row)


def get_posts(
    sort="confidence_asc",
    label_filter=None,
    lang=None,
    reviewed=None,
    confidence_min=None,
    confidence_max=None,
    disagreement=False,
    unsure=None,
    hard_set=None,
    search=None,
    page=1,
    per_page=50,
):
    conditions = []
    params = []

    if label_filter is not None:
        conditions.append("current_label = ?")
        params.append(int(label_filter))

    if lang:
        conditions.append("lang = ?")
        params.append(lang)

    if reviewed is not None:
        conditions.append("is_reviewed = ?")
        params.append(int(reviewed))

    if unsure is not None:
        conditions.append("is_unsure = ?")
        params.append(int(unsure))

    if hard_set is not None:
        conditions.append("in_hard_test_set = ?")
        params.append(int(hard_set))

    if confidence_min is not None:
        conditions.append("model_confidence >= ?")
        params.append(float(confidence_min))

    if confidence_max is not None:
        conditions.append("model_confidence <= ?")
        params.append(float(confidence_max))

    if disagreement:
        conditions.append("model_predicted_label != current_label")

    if search:
        conditions.append("(text LIKE ? OR author_handle LIKE ?)")
        term = f"%{search}%"
        params.extend([term, term])

    where = "WHERE " + " AND ".join(conditions) if conditions else ""

    sort_map = {
        "confidence_asc": "model_confidence ASC",
        "confidence_desc": "model_confidence DESC",
        "newest": "created_at DESC",
        "oldest": "created_at ASC",
    }
    order = sort_map.get(sort, "model_confidence ASC")

    offset = (page - 1) * per_page

    with get_db() as conn:
        count = conn.execute(
            f"SELECT COUNT(*) FROM posts {where}", params
        ).fetchone()[0]

        rows = conn.execute(
            f"SELECT * FROM posts {where} ORDER BY {order} LIMIT ? OFFSET ?",
            params + [per_page, offset],
        ).fetchall()

        return {
            "posts": [dict(r) for r in rows],
            "total": count,
            "page": page,
            "per_page": per_page,
            "total_pages": max(1, (count + per_page - 1) // per_page),
        }


def set_label(post_id: int, new_label: int, note: str = ""):
    with get_db() as conn:
        row = conn.execute(
            "SELECT current_label FROM posts WHERE id = ?", (post_id,)
        ).fetchone()
        if not row:
            return None
        old_label = row["current_label"]

        conn.execute(
            """UPDATE posts
               SET current_label = ?, is_reviewed = 1, reviewed_at = datetime('now'), review_note = ?
               WHERE id = ?""",
            (new_label, note, post_id),
        )
        conn.execute(
            "INSERT INTO label_history (post_id, old_label, new_label, note) VALUES (?, ?, ?, ?)",
            (post_id, old_label, new_label, note),
        )
        return dict(
            conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        )


def toggle_unsure(post_id: int):
    with get_db() as conn:
        conn.execute(
            "UPDATE posts SET is_unsure = 1 - is_unsure, is_reviewed = 1, reviewed_at = datetime('now') WHERE id = ?",
            (post_id,),
        )
        return dict(
            conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        )


def toggle_hard_set(post_id: int):
    with get_db() as conn:
        conn.execute(
            "UPDATE posts SET in_hard_test_set = 1 - in_hard_test_set WHERE id = ?",
            (post_id,),
        )
        return dict(
            conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        )


def get_post(post_id: int):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        return dict(row) if row else None


def export_hard_test_set():
    """Export all posts marked as hard test set (includes all columns including image_alt_text)."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM posts WHERE in_hard_test_set = 1 ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]


def export_corrections():
    """Export all posts with label corrections (includes all columns including image_alt_text)."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM posts WHERE current_label != original_label ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]


def export_non_hard_test_set():
    """Export all posts not in hard test set (includes all columns including image_alt_text)."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM posts WHERE in_hard_test_set = 0 ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]


def get_languages():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT DISTINCT lang FROM posts WHERE lang IS NOT NULL AND lang != '' ORDER BY lang"
        ).fetchall()
        return [r["lang"] for r in rows]
