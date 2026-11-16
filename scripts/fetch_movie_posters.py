
import os
import re
import csv
import json
import urllib.parse
import urllib.request
import urllib.error

from pathlib import Path
from difflib import SequenceMatcher

from dotenv import load_dotenv


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

SOURCE_FILE = ROOT / "data" / "raw" / "indian_movies_corrected.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "movie_posters.csv"

IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

load_dotenv(ROOT / ".env")

ACCESS_TOKEN = os.getenv("TMDB_ACCESS_TOKEN")

if not ACCESS_TOKEN:
    raise ValueError(
        "TMDB_ACCESS_TOKEN not found. Check your .env file."
    )

API_BASE_URL = "https://api.themoviedb.org/3"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def normalise_title(title):
    """Remove punctuation and normalise movie titles."""
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(title).lower()
    )


def make_request(url):
    """Send an authenticated request to TMDB."""

    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {ACCESS_TOKEN}",
            "accept": "application/json"
        }
    )

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise RuntimeError(
                "TMDB authentication failed. Check your access token."
            )

        if error.code == 429:
            raise RuntimeError(
                "TMDB rate limit reached. Try again later."
            )

        raise RuntimeError(
            f"TMDB API error: HTTP {error.code}"
        )


def verify_image(url):
    """Check whether the poster URL actually responds."""

    if not url:
        return False

    request = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "MovieRecommendation-MVP"}
    )

    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status == 200

    except Exception:
        return False


# --------------------------------------------------
# TMDB SEARCH AND MATCHING
# --------------------------------------------------

def search_movie(title, year):
    """Search TMDB and select the most plausible match."""

    params = {
        "query": title,
        "include_adult": "false",
        "language": "en-US"
    }

    if year:
        params["year"] = str(year)

    url = (
        f"{API_BASE_URL}/search/movie?"
        f"{urllib.parse.urlencode(params)}"
    )

    data = make_request(url)
    results = data.get("results", [])

    if not results:
        return None

    source_title = normalise_title(title)

    ranked_results = []

    for movie in results:
        tmdb_title = movie.get("title", "")
        original_title = movie.get("original_title", "")

        title_similarity = max(
            SequenceMatcher(
                None,
                source_title,
                normalise_title(tmdb_title)
            ).ratio(),
            SequenceMatcher(
                None,
                source_title,
                normalise_title(original_title)
            ).ratio()
        )

        release_date = movie.get("release_date", "")
        release_year = None

        if len(release_date) >= 4:
            try:
                release_year = int(release_date[:4])
            except ValueError:
                pass

        year_difference = (
            abs(int(year) - release_year)
            if year and release_year
            else 999
        )

        # Prefer matching titles and release years.
        score = title_similarity * 0.8

        if year_difference == 0:
            score += 0.2
        elif year_difference == 1:
            score += 0.1
        elif year_difference > 2:
            score -= 0.2

        ranked_results.append(
            (score, title_similarity, year_difference, movie)
        )

    ranked_results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    best_score, similarity, year_difference, best_match = (
        ranked_results[0]
    )

    # Don't confidently assign weak or ambiguous matches.
    if similarity < 0.65 or year_difference > 2:
        return {
            "match_status": "needs_review",
            "tmdb_id": best_match.get("id"),
            "matched_title": best_match.get("title"),
            "poster_path": best_match.get("poster_path"),
            "release_date": best_match.get("release_date"),
            "poster_url": None,
            "image_verified": False
        }

    poster_path = best_match.get("poster_path")

    poster_url = (
        f"{IMAGE_BASE_URL}{poster_path}"
        if poster_path
        else None
    )

    image_verified = verify_image(poster_url)

    return {
        "match_status": (
            "matched" if image_verified else "poster_unavailable"
        ),
        "tmdb_id": best_match.get("id"),
        "matched_title": best_match.get("title"),
        "poster_path": poster_path,
        "release_date": best_match.get("release_date"),
        "poster_url": poster_url,
        "image_verified": image_verified
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nTMDB POSTER FETCHER")
    print("-" * 45)

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Movie dataset not found: {SOURCE_FILE}"
        )

    with open(SOURCE_FILE, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        movies = list(reader)

    if not movies:
        raise ValueError("Movie dataset is empty.")

    required_columns = {"movie_id", "title", "year", "language"}
    missing_columns = required_columns - set(movies[0].keys())

    if missing_columns:
        raise ValueError(
            f"Missing columns in source CSV: {missing_columns}"
        )

    # Test only five movies for now.
    test_movies = movies

    print(f"\nTesting {len(test_movies)} movies...\n")

    output_rows = []

    for index, movie in enumerate(test_movies, start=1):

        title = movie["title"]
        year = movie["year"]

        print(f"[{index}/5] Searching: {title} ({year})")

        try:
            match = search_movie(title, year)

            if match is None:
                match = {
                    "match_status": "not_found",
                    "tmdb_id": None,
                    "matched_title": None,
                    "poster_path": None,
                    "release_date": None,
                    "poster_url": None,
                    "image_verified": False
                }

            row = {
                "movie_id": movie["movie_id"],
                "title": title,
                "year": year,
                "language": movie["language"],
                **match
            }

            output_rows.append(row)

            print(f"    Match: {match['matched_title']}")
            print(f"    Status: {match['match_status']}")

            if match["poster_url"]:
                print(f"    Poster: {match['poster_url']}")

        except Exception as error:
            print(f"    ERROR: {error}")

            output_rows.append({
                "movie_id": movie["movie_id"],
                "title": title,
                "year": year,
                "language": movie["language"],
                "match_status": "error",
                "tmdb_id": None,
                "matched_title": None,
                "poster_path": None,
                "release_date": None,
                "poster_url": None,
                "image_verified": False
            })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "movie_id",
        "title",
        "year",
        "language",
        "tmdb_id",
        "matched_title",
        "release_date",
        "poster_path",
        "poster_url",
        "match_status",
        "image_verified"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(output_rows)

    successful = sum(
        row["image_verified"] for row in output_rows
    )

    print("\n" + "-" * 45)
    print("POSTER FETCH COMPLETE")
    print(f"Verified images: {successful}/{len(test_movies)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
