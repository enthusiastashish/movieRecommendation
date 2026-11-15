
from pathlib import Path

import pandas as pd

from scripts.recommendation_core import (
    ATTRIBUTES,
    calculate_attribute_weights,
    calculate_compatibility,
    satisfies_constraints,
)
from scripts.recommendation_engine import (
    load_catalogue,
    load_json,
    combine_preferences,
    explain_recommendation,
)
from scripts.conversation.intent_schema import RecommendationIntent


ROOT = Path(__file__).resolve().parent.parent

PROFILE_PATH = ROOT / "data" / "processed" / "user_profile.json"
HISTORY_PATH = ROOT / "data" / "processed" / "rating_history.json"

# Soft preferences influence ranking without excluding other movies.
SOFT_PREFERENCE_WEIGHT = 0.10

# Existing session preference weighting from the CLI engine.
SESSION_WEIGHT_MULTIPLIER = 3.0


def _normalise(value):
    """Normalise text for case-insensitive comparisons."""
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()


def _parse_genres(value):
    """Convert a semicolon-separated genre string into a set."""
    if pd.isna(value):
        return set()

    return {
        genre.strip().casefold()
        for genre in str(value).split(";")
        if genre.strip()
    }


def _build_session_preferences(intent):
    """
    Convert conversational attribute targets into the format
    already supported by recommendation_engine.py.
    """
    session_preferences = {}

    for attribute, preference in intent.preferences.items():
        if preference.target is None:
            continue

        weight = (
            SESSION_WEIGHT_MULTIPLIER
            * preference.importance
        )

        if weight <= 0:
            continue

        session_preferences[attribute] = {
            "target": preference.target,
            "weight": weight,
        }

    return session_preferences


def _build_constraints(intent):
    """Convert attribute minimum/maximum values into core constraints."""
    constraints = {}

    for attribute, preference in intent.preferences.items():
        rule = {}

        if preference.minimum is not None:
            rule["min"] = preference.minimum

        if preference.maximum is not None:
            rule["max"] = preference.maximum

        if rule:
            constraints[attribute] = rule

    return constraints


def _apply_hard_filters(movies, filters):
    """Apply mandatory language, genre and year restrictions."""
    result = movies.copy()

    hard_languages = {
        _normalise(language)
        for language in filters.languages
    }

    if hard_languages:
        result = result[
            result["language"].apply(_normalise).isin(hard_languages)
        ]

    hard_genres = {
        _normalise(genre)
        for genre in filters.genres
    }

    if hard_genres:
        result = result[
            result["genres"].apply(
                lambda value: hard_genres.issubset(_parse_genres(value))
            )
        ]

    if filters.minimum_year is not None:
        result = result[
            pd.to_numeric(result["year"], errors="coerce")
            >= filters.minimum_year
        ]

    if filters.maximum_year is not None:
        result = result[
            pd.to_numeric(result["year"], errors="coerce")
            <= filters.maximum_year
        ]

    return result


def _calculate_soft_preference_score(movie, filters):
    """
    Calculate a score between 0 and 1 for soft language and genre
    preferences. A partial genre match receives partial credit.
    """
    category_scores = []

    preferred_languages = {
        _normalise(language)
        for language in filters.preferred_languages
    }

    if preferred_languages:
        movie_language = _normalise(movie["language"])

        category_scores.append(
            1.0 if movie_language in preferred_languages else 0.0
        )

    preferred_genres = {
        _normalise(genre)
        for genre in filters.preferred_genres
    }

    if preferred_genres:
        movie_genres = _parse_genres(movie["genres"])

        matching = len(preferred_genres.intersection(movie_genres))

        category_scores.append(
            matching / len(preferred_genres)
        )

    if not category_scores:
        return 0.0

    return sum(category_scores) / len(category_scores)


def _get_excluded_movie_ids(history, include_watched):
    """Return rated movie IDs unless the user explicitly includes watched films."""
    if include_watched:
        return set()

    return {
        int(record["movie_id"])
        for record in history
    }


def recommend_movies(
    intent: RecommendationIntent,
    top_n: int = 5,
    previously_recommended_titles=None,
):
    """
    Generate recommendations from a structured conversational intent.

    Returns a pandas DataFrame containing ranked movie records,
    compatibility scores, ranking scores and explanations.

    Does not modify the user profile or rating history.
    """

    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    if previously_recommended_titles is None:
        previously_recommended_titles = []

    # 1. Load existing data.
    movies = load_catalogue()
    user_profile = load_json(PROFILE_PATH)
    rating_history = load_json(HISTORY_PATH)

    missing_attributes = [
        attribute
        for attribute in ATTRIBUTES
        if attribute not in user_profile
    ]

    if missing_attributes:
        raise ValueError(
            f"User profile is missing attributes: {missing_attributes}"
        )

    # 2. Build scoring inputs from the conversational intent.
    session_preferences = _build_session_preferences(intent)
    constraints = _build_constraints(intent)

    attribute_weights = calculate_attribute_weights(user_profile)

    combined_profile, combined_weights = combine_preferences(
        user_profile,
        attribute_weights,
        session_preferences,
    )

    # 3. Exclude rated movies unless the user wants watched movies included.
    excluded_ids = _get_excluded_movie_ids(
        rating_history,
        intent.filters.include_watched,
    )

    candidates = movies[
        ~movies["movie_id"].astype(int).isin(excluded_ids)
    ].copy()

    # 4. Exclude titles explicitly mentioned in the conversation.
    excluded_titles = {
        _normalise(title)
        for title in intent.filters.exclude_titles
    }

    excluded_titles.update(
        _normalise(title)
        for title in previously_recommended_titles
    )

    if excluded_titles:
        candidates = candidates[
            ~candidates["title"].apply(_normalise).isin(excluded_titles)
        ]

    # 5. Apply hard language, genre and year filters.
    candidates = _apply_hard_filters(
        candidates,
        intent.filters,
    )

    # 6. Apply attribute constraints.
    if constraints:
        candidates = candidates[
            candidates.apply(
                lambda movie: satisfies_constraints(movie, constraints),
                axis=1,
            )
        ]

    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "movie_id",
                "title",
                "year",
                "language",
                "recommendation_score",
                "soft_preference_score",
                "ranking_score",
                "explanations",
            ]
        )

    # 7. Calculate the original compatibility score.
    candidates["recommendation_score"] = candidates.apply(
        lambda movie: calculate_compatibility(
            movie,
            combined_profile,
            combined_weights,
        ),
        axis=1,
    )

    # 8. Calculate soft language and genre preference scores.
    candidates["soft_preference_score"] = candidates.apply(
        lambda movie: _calculate_soft_preference_score(
            movie,
            intent.filters,
        ),
        axis=1,
    )

    has_soft_preferences = bool(
        intent.filters.preferred_languages
        or intent.filters.preferred_genres
    )

    # Keep the original compatibility score separate.
    if has_soft_preferences:
        candidates["ranking_score"] = (
            (1 - SOFT_PREFERENCE_WEIGHT)
            * candidates["recommendation_score"]
            + SOFT_PREFERENCE_WEIGHT
            * candidates["soft_preference_score"]
        )
    else:
        candidates["ranking_score"] = candidates[
            "recommendation_score"
        ]

    # 9. Generate explanations using the existing engine function.
    candidates["explanations"] = candidates.apply(
        lambda movie: explain_recommendation(
            movie,
            combined_profile,
            combined_weights,
            session_preferences,
        )[:3],
        axis=1,
    )

    # 10. Rank and return the requested number of movies.
    recommendations = candidates.sort_values(
        by=["ranking_score", "recommendation_score"],
        ascending=False,
    ).reset_index(drop=True)

    return recommendations.head(top_n)
