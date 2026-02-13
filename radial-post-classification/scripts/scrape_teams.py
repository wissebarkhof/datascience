"""Scrape cycling team names from procyclingstats.com.

This script collects all cycling team names from procyclingstats.com across
different categories (World/Pro, Continental, Development, Club teams) and
saves them as individual keywords to data/cycling_teams.txt.

The extracted keywords are used by src/features.py for team mention detection
in post classification.

Usage:
    python scripts/scrape_teams.py

Output:
    data/cycling_teams.txt - List of team keywords (one per line)

Note:
    The data/ directory is gitignored. Run this script to regenerate the
    teams list when needed (e.g., at the start of a new season).
"""

import re
import time
from pathlib import Path

import cloudscraper
from bs4 import BeautifulSoup


def scrape_teams_from_page(url: str, scraper) -> set[str]:
    """Scrape team names from a single procyclingstats page.

    Args:
        url: URL of the teams page to scrape
        scraper: Cloudscraper session

    Returns:
        Set of team names (lowercase, cleaned)
    """
    print(f"Scraping {url}...")

    response = scraper.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.content, "html.parser")
    teams = set()

    # Find team links - they have href starting with 'team/' (not 'teams/')
    # Example: <a href="team/ineos-grenadiers-2026">INEOS Grenadiers</a>
    for link in soup.find_all("a", href=True):
        href = link["href"]
        # Match links that are team pages (not teams overview pages)
        if href.startswith("team/") and href != "team/":
            # Extract team name from link text
            team_name = link.get_text(strip=True)
            if team_name and len(team_name) > 2:  # Filter out very short names
                # Clean the team name - returns list of keywords
                keywords = clean_team_name(team_name)
                teams.update(keywords)

    print(f"  Found {len(teams)} unique keywords")
    return teams


def clean_team_name(name: str) -> list[str]:
    """Clean team name and extract keywords for matching.

    Args:
        name: Raw team name (e.g., "UAE Team Emirates - XRG")

    Returns:
        List of cleaned keywords from the team name, with common words filtered
    """
    # Convert to lowercase
    name = name.lower()

    # Remove year info like "2025" or "(2024)"
    name = re.sub(r"\s*\(?\d{4}\)?\s*", "", name)

    # Remove common suffixes/prefixes
    name = re.sub(r"\s*(cycling\s*team|development\s*team|ct|wt|prt)\s*$", "", name)

    # Replace common separators with spaces
    name = re.sub(r"[\-|\/]", " ", name)

    # Remove special characters but keep spaces
    name = re.sub(r"[^\w\s]", "", name)

    # Split into words and filter
    words = name.split()

    # Filter out common/generic words
    stopwords = {
        # Generic team/cycling terms (too common)
        "team",
        "cycling",
        "bike",
        "pro",
        "development",
        "academy",
        "club",
        "sport",
        "racing",
        "ride",
        "riders",
        # Common words
        "center",
        "centre",
        "color",
        "colors",
        "group",
        "foundation",
        # Articles and prepositions
        "de",
        "la",
        "le",
        "the",
        "a",
        "an",
        "of",
        "and",
        "or",
        "in",
        "on",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        # Common place prefixes
        "san",
        "saint",
        "santa",
        "los",
        "las",
        "rio",
        # Generic descriptors
        "national",
        "international",
        "united",
        "project",
        "junior",
        "continental",
        "world",
        # Common business words
        "auto",
        "bank",
        "insurance",
        "construction",
        "energy",
        "hotel",
        # Common 3-letter words that aren't team-specific
        "one",
        "two",
        "may",
        "see",
        "car",
        "net",
        "red",
        "run",
        "all",
        "our",
        "out",
        "day",
        "get",
        "new",
        "now",
        "old",
        "way",
        "men",
        "man",
    }

    # Keep words that are:
    # - Longer than 3 characters OR
    # - 3 characters but not in stopwords (e.g., "uae" is ok)
    keywords = [w for w in words if len(w) >= 3 and w not in stopwords]

    return keywords


def scrape_all_teams() -> set[str]:
    """Scrape teams from all category pages.

    Returns:
        Set of all unique team names
    """
    base_url = "https://www.procyclingstats.com/teams"

    # Category pages to scrape
    categories = [
        "",  # Main page (Men's World & ProTeams)
        "/worldteams-women",  # Women's World & ProTeams
        "/continental",  # Continental teams
        "/development",  # Development teams
        "/club",  # Club teams
    ]

    # Create cloudscraper session to bypass Cloudflare
    scraper = cloudscraper.create_scraper(
        browser={"browser": "chrome", "platform": "darwin", "mobile": False}
    )

    all_teams = set()

    for category in categories:
        url = f"{base_url}{category}"
        try:
            teams = scrape_teams_from_page(url, scraper)
            all_teams.update(teams)
            time.sleep(2)  # Be nice to the server
        except Exception as e:
            print(f"Error scraping {url}: {e}")
            continue

    return all_teams


def main():
    """Main entry point."""
    print("Starting team scraper for procyclingstats.com")
    print("=" * 60)

    # Scrape all teams
    teams = scrape_all_teams()

    print()
    print(f"Total unique teams found: {len(teams)}")

    # Sort teams alphabetically
    teams_sorted = sorted(teams)

    # Save to file in data directory
    output_file = Path(__file__).parent.parent / "data" / "cycling_teams.txt"
    output_file.parent.mkdir(exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        for team in teams_sorted:
            f.write(f"{team}\n")

    print(f"Saved {len(teams_sorted)} teams to {output_file}")

    # Show a sample
    print("\nSample teams:")
    for team in teams_sorted[:10]:
        print(f"  - {team}")
    if len(teams_sorted) > 10:
        print(f"  ... and {len(teams_sorted) - 10} more")


if __name__ == "__main__":
    main()
