"""Feature engineering for cycling post classification."""

import re
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def load_teams_from_file() -> list[str]:
    """Load cycling team keywords from data/cycling_teams.txt.

    Returns:
        List of team keywords (lowercase, filtered). Falls back to hardcoded list if not found.
    """
    teams_file = Path(__file__).parent.parent / "data" / "cycling_teams.txt"

    if teams_file.exists():
        with open(teams_file, "r", encoding="utf-8") as f:
            return [
                line.strip().lower()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
    else:
        # Fallback to original hardcoded list
        return ["jumbo", "visma", "uae", "ineos", "quickstep", "movistar", "bahrain"]


# Cycling-specific keywords and patterns
CYCLING_KEYWORDS = {
    "races": ["tour", "giro", "vuelta", "classics", "monument", "stage", "peloton"],
    "teams": load_teams_from_file(),
    "riders": ["pogacar", "vingegaard", "evenepoel", "roglic", "van aert"],
    "terms": ["cycling", "cyclist", "bike", "bicycle", "ride", "watts", "sprint", "gc"],
}

CYCLING_URLS = ["strava.com", "procyclingstats.com", "cyclingnews.com"]


def extract_text_features(text: str) -> Dict[str, Any]:
    """Extract text-based features from post text."""
    if pd.isna(text):
        text = ""

    text_lower = text.lower()

    features = {
        # Basic text stats
        "text_length": len(text),
        "word_count": len(text.split()),
        "has_url": bool(re.search(r"https?://", text)),
        "url_count": len(re.findall(r"https?://", text)),
        "has_hashtag": "#" in text,
        "hashtag_count": text.count("#"),
        "has_mention": "@" in text,
        "mention_count": text.count("@"),
        # Cycling-specific features
        "has_cycling_keyword": any(
            keyword in text_lower for keywords in CYCLING_KEYWORDS.values() for keyword in keywords
        ),
        "cycling_keyword_count": sum(
            text_lower.count(keyword)
            for keywords in CYCLING_KEYWORDS.values()
            for keyword in keywords
        ),
        "has_cycling_url": any(url in text_lower for url in CYCLING_URLS),
        # Specific cycling contexts
        "mentions_race": any(race in text_lower for race in CYCLING_KEYWORDS["races"]),
        "mentions_team": any(team in text_lower for team in CYCLING_KEYWORDS["teams"]),
    }

    return features


def extract_metadata_features(row: pd.Series) -> Dict[str, Any]:
    """Extract metadata features from post."""
    features = {
        "has_images": bool(row.get("has_images", 0)),
        "image_count": int(row.get("image_count", 0)),
        "has_external_link": bool(row.get("has_external_link", 0)),
        "has_quote": bool(row.get("has_quote", 0)),
        "is_reply": bool(row.get("is_reply", 0)),
        "like_count": int(row.get("like_count", 0)),
        "repost_count": int(row.get("repost_count", 0)),
        "reply_count": int(row.get("reply_count", 0)),
    }

    return features


def add_features(df: pd.DataFrame, text_col: str = "text_cleaned") -> pd.DataFrame:
    """
    Add engineered features to dataframe.

    Args:
        df: DataFrame with posts
        text_col: Column name containing cleaned text

    Returns:
        DataFrame with additional feature columns
    """
    df = df.copy()

    # Extract text features
    text_features = df[text_col].apply(extract_text_features)
    text_features_df = pd.DataFrame(text_features.tolist(), index=df.index)

    # Extract metadata features
    metadata_features = df.apply(extract_metadata_features, axis=1)
    metadata_features_df = pd.DataFrame(metadata_features.tolist(), index=df.index)

    # Combine all features
    df = pd.concat([df, text_features_df, metadata_features_df], axis=1)

    return df


def get_feature_columns() -> list[str]:
    """Return list of all engineered feature column names."""
    # Get sample features to extract column names
    sample_text_features = extract_text_features("sample text")
    sample_metadata_features = extract_metadata_features(pd.Series())

    return list(sample_text_features.keys()) + list(sample_metadata_features.keys())
