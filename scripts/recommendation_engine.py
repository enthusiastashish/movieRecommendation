import json
from pathlib import Path

import pandas as pd

from scripts.recommendation_core import (
    ATTRIBUTES,
    calculate_attribute_weights,
    calculate_compatibility,
    satisfies_constraints,
)

ROOT = Path(__file__).resolve().parent.parent

# The combined catalogue contains the 360 reviewed movies plus any movies
# whose taste attributes were predicted by the Movie Taste Model.
CATALOGUE_PATH = ROOT / "data" / "processed" / "recommendation_catalogue.csv"
PROFILE_PATH = ROOT / "data" / "processed" / "user_profile.json"
HISTORY_PATH = ROOT / "data" / "processed" / "rating_history.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_catalogue():
    if not CATALOGUE_PATH.exists():
        raise FileNotFoundError(
            f"Combined catalogue not found: {CATALOGUE_PATH}\n"
            "Run: python -m scripts.build_recommendation_catalogue"
        )

    movies = pd.read_csv(CATALOGUE_PATH)

    required = ["movie_id", "title", "year", "language", *ATTRIBUTES]
    missing = [column for column in required if column not in movies.columns]
    if missing:
        raise ValueError(f"Catalogue is missing required columns: {missing}")

    if movies["movie_id"].duplicated().any():
        raise ValueError("Duplicate movie IDs found in recommendation catalogue.")

    if movies[ATTRIBUTES].isna().any().any():
        raise ValueError("Missing taste attribute values found in recommendation catalogue.")

    return movies


def get_session_preferences():
    session_preferences = {}

    print("\nConfigure your movie preferences")
    print("Enter a value between 0 and 1.")
    print("Press Enter to skip an attribute.\n")

    attributes_to_configure = [
        "pacing",
        "suspense",
        "complexity",
        "emotional_intensity",
        "darkness",
    ]

    for attribute in attributes_to_configure:
        value = input(f"Desired {attribute} (0-1): ").strip()

        if value == "":
            continue

        try:
            value = float(value)
            if not 0 <= value <= 1:
                print("Enter a value between 0 and 1. Skipping.")
                continue

            session_preferences[attribute] = {
                "target": value,
                "weight": 3,
            }
        except ValueError:
            print("Invalid input. Skipping this attribute.")

    return session_preferences


def get_session_constraints():
    constraints = {}

    print("\nConfigure movie restrictions")
    print("Leave blank to skip an attribute.\n")

    attributes_to_configure = [
        "romance",
        "darkness",
        "violence",
        "suspense",
        "pacing",
    ]

    for attribute in attributes_to_configure:
        rule = {}

        minimum = input(f"Minimum allowed {attribute} (0-1): ").strip()
        maximum = input(f"Maximum allowed {attribute} (0-1): ").strip()

        try:
            if minimum:
                minimum_value = float(minimum)
                if not 0 <= minimum_value <= 1:
                    print("Invalid minimum. Skipping attribute.")
                    continue
                rule["min"] = minimum_value

            if maximum:
                maximum_value = float(maximum)
                if not 0 <= maximum_value <= 1:
                    print("Invalid maximum. Skipping attribute.")
                    continue
                rule["max"] = maximum_value

            if (
                "min" in rule
                and "max" in rule
                and rule["min"] > rule["max"]
            ):
                print("Minimum cannot exceed maximum. Skipping attribute.")
                continue

            if rule:
                constraints[attribute] = rule

        except ValueError:
            print("Invalid input. Skipping this attribute.")

    return constraints


def combine_preferences(user_profile, attribute_weights, session_preferences):
    combined_profile = user_profile.copy()
    combined_weights = attribute_weights.copy()

    for attribute, session in session_preferences.items():
        learned_weight = attribute_weights[attribute]
        session_weight = session["weight"]
        total_weight = learned_weight + session_weight

        if total_weight == 0:
            continue

        learned_value = float(user_profile[attribute])
        session_value = float(session["target"])

        combined_profile[attribute] = (
            learned_weight * learned_value
            + session_weight * session_value
        ) / total_weight

        combined_weights[attribute] = total_weight

    return combined_profile, combined_weights


def explain_recommendation(
    movie,
    combined_profile,
    combined_weights,
    session_preferences,
):
    contributions = []

    for attribute in ATTRIBUTES:
        movie_value = float(movie[attribute])
        user_value = float(combined_profile[attribute])
        weight = float(combined_weights[attribute])

        compatibility = 1 - abs(movie_value - user_value)
        contribution = weight * compatibility

        source = (
            "Session + long-term"
            if attribute in session_preferences
            else "Long-term"
        )

        contributions.append({
            "attribute": attribute,
            "movie_value": movie_value,
            "user_value": user_value,
            "compatibility": compatibility,
            "contribution": contribution,
            "source": source,
        })

    contributions.sort(
        key=lambda item: item["contribution"],
        reverse=True,
    )
    return contributions


def diagnose_constraints(unrated_movies, constraints):
    print("\nConstraint diagnostics:")
    relaxation_results = {}

    for attribute, rule in constraints.items():
        mask = pd.Series(True, index=unrated_movies.index)

        if "min" in rule:
            mask &= unrated_movies[attribute] >= rule["min"]
        if "max" in rule:
            mask &= unrated_movies[attribute] <= rule["max"]

        passing = int(mask.sum())
        print(
            f"{attribute}: {passing}/{len(unrated_movies)} "
            f"movies satisfy {rule}"
        )

        relaxed_constraints = {
            key: value
            for key, value in constraints.items()
            if key != attribute
        }
        relaxed_movies = unrated_movies[
            unrated_movies.apply(
                lambda movie: satisfies_constraints(movie, relaxed_constraints),
                axis=1,
            )
        ]
        relaxation_results[attribute] = len(relaxed_movies)

    print("\nSuggested relaxation:")
    if not constraints:
        print("No restrictions were applied.")
    elif relaxation_results:
        best_option = max(relaxation_results, key=relaxation_results.get)
        if relaxation_results[best_option] > 0:
            print(
                f"Consider relaxing the {best_option} restriction. "
                f"This would make {relaxation_results[best_option]} movies eligible."
            )
        else:
            print("No single restriction relaxation produces recommendations.")


def main():
    df = load_catalogue()
    user_profile = load_json(PROFILE_PATH)
    rating_history = load_json(HISTORY_PATH)

    missing_profile_attributes = [
        attribute for attribute in ATTRIBUTES if attribute not in user_profile
    ]
    if missing_profile_attributes:
        raise ValueError(
            f"User profile is missing attributes: {missing_profile_attributes}"
        )

    # Confirm each historical movie ID exists in the new catalogue.
    catalogue_ids = set(df["movie_id"].astype(int))
    rated_movie_ids = {
        int(record["movie_id"])
        for record in rating_history
    }
    unknown_ids = rated_movie_ids - catalogue_ids
    if unknown_ids:
        raise ValueError(
            "Some rating-history movie IDs are absent from the new catalogue: "
            f"{sorted(unknown_ids)}. Stop rather than silently losing ratings."
        )

    print(f"\nMovies in recommendation catalogue: {len(df)}")
    print(f"Recorded user ratings: {len(rating_history)}")
    if "annotation_type" in df.columns:
        print("\nCatalogue sources:")
        print(df["annotation_type"].value_counts().to_string())

    session_preferences = get_session_preferences()
    constraints = get_session_constraints()

    attribute_weights = calculate_attribute_weights(user_profile)
    combined_profile, combined_weights = combine_preferences(
        user_profile,
        attribute_weights,
        session_preferences,
    )

    print("\nCombined Session Preferences:\n")
    for attribute in session_preferences:
        print(
            f"{attribute}: {combined_profile[attribute]:.3f} "
            f"(learned: {float(user_profile[attribute]):.3f})"
        )

    print("\nLearned Attribute Weights:\n")
    for attribute, weight in attribute_weights.items():
        print(f"{attribute}: {weight:.3f}")

    print("\nCombined Attribute Weights:\n")
    for attribute, weight in combined_weights.items():
        print(f"{attribute}: {weight:.3f}")

    unrated_movies = df[
        ~df["movie_id"].astype(int).isin(rated_movie_ids)
    ].copy()

    eligible_movies = unrated_movies[
        unrated_movies.apply(
            lambda movie: satisfies_constraints(movie, constraints),
            axis=1,
        )
    ].copy()

    filtered_count = len(unrated_movies) - len(eligible_movies)

    print(f"\nUnrated movies: {len(unrated_movies)}")
    print(f"Excluded by constraints: {filtered_count}")
    print(f"Eligible movies: {len(eligible_movies)}")

    diagnose_constraints(unrated_movies, constraints)

    if eligible_movies.empty:
        print(
            "\nNo movies satisfy all your restrictions. "
            "Try relaxing one or more constraints."
        )
        return

    eligible_movies["old_score"] = eligible_movies.apply(
        lambda movie: calculate_compatibility(
            movie, user_profile, attribute_weights
        ),
        axis=1,
    )

    eligible_movies["recommendation_score"] = eligible_movies.apply(
        lambda movie: calculate_compatibility(
            movie, combined_profile, combined_weights
        ),
        axis=1,
    )

    comparison_columns = [
        "title", "year", "language", "old_score", "recommendation_score"
    ]
    comparison = eligible_movies[comparison_columns].sort_values(
        "recommendation_score",
        ascending=False,
    )

    print("\nOld vs Session-Based Rankings:\n")
    print(comparison.head(10).to_string(index=False))

    recommendations = eligible_movies.sort_values(
        by="recommendation_score",
        ascending=False,
    )

    print("\nYour Top 5 Recommendations:\n")

    for _, movie in recommendations.head(5).iterrows():
        print("\n" + "=" * 55)
        print(f"{movie['title']} ({int(movie['year'])})")
        print(f"Language: {movie['language']}")
        print(f"Compatibility: {movie['recommendation_score']:.3f}")

        annotation_type = movie.get("annotation_type", "unknown")
        if annotation_type == "model_predicted":
            print("Attribute source: MODEL-PREDICTED (not human-reviewed)")
        else:
            print("Attribute source: human-reviewed, AI-assisted")

        explanations = explain_recommendation(
            movie,
            combined_profile,
            combined_weights,
            session_preferences,
        )

        print("\nWhy this movie?")
        for item in explanations[:3]:
            compatibility = item["compatibility"]

            if compatibility >= 0.85:
                match_level = "Strong match"
            elif compatibility >= 0.65:
                match_level = "Good match"
            else:
                match_level = "Partial match"

            direction = "lower" if item["user_value"] < 0.5 else "higher"

            print(
                f"- {match_level} for {item['attribute']} "
                f"[{item['source']}]: "
                f"movie={item['movie_value']:.2f}, "
                f"your preference={item['user_value']:.2f} ({direction})"
            )


if __name__ == "__main__":
    main()
