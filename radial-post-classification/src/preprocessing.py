import re

import pandas as pd


def extract_url_tokens(url):
    """Extract meaningful tokens from a URL"""
    url = re.sub(r"https?://", "", url)
    url = re.sub(r"^www\.", "", url)
    parts = url.split("/")
    tokens = []
    for part in parts:
        sub_parts = re.split(r"[.\-_]", part)
        tokens.extend(sub_parts)
    tokens = [t for t in tokens if t and len(t) > 1]
    return " ".join(tokens)


def clean_author_handle(handle):
    """Clean author handle by removing TLDs and bsky.social suffix.

    Args:
        handle: Raw author handle (e.g., "domestiquecycling.com")

    Returns:
        Cleaned handle (e.g., "domestiquecycling")
    """
    if pd.isna(handle):
        return ""
    # Remove common TLDs and bsky.social
    handle = re.sub(r"\.(com|fr|co\.uk|net|org|io|social|bsky\.social)$", "", str(handle))
    return handle.strip()


def merge_text_with_author(df, text_columns, include_author=True):
    """Merge text columns with author information.

    Args:
        df: DataFrame with text and optional author columns
        text_columns: List of text column names to merge
        include_author: Whether to include author handle/display name (default: True)

    Returns:
        DataFrame with 'merged_text' column
    """
    df = df.copy()
    columns_to_merge = text_columns.copy()

    # Add author handle if available and enabled
    if include_author and "author_handle" in df.columns:
        df["author_handle_cleaned"] = df["author_handle"].apply(clean_author_handle)
        columns_to_merge.append("author_handle_cleaned")

    # Add author display name if available and enabled
    if include_author and "author_display_name" in df.columns:
        columns_to_merge.append("author_display_name")

    # Fill NaN and merge all columns
    df[columns_to_merge] = df[columns_to_merge].fillna("")
    df["merged_text"] = df[columns_to_merge].apply(lambda x: " ".join(x.astype(str)), axis=1)

    return df


def clean_text(text):
    """Text cleaning that preserves URL semantics"""
    if pd.isna(text):
        return ""
    urls = re.findall(r"http\S+|www\S+|https\S+", text, flags=re.MULTILINE)
    for url in urls:
        url_tokens = extract_url_tokens(url)
        text = text.replace(url, f" {url_tokens} ")
    text = " ".join(text.split())
    return text.strip()
