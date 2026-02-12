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
