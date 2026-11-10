
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)

# User preferences
preferences = {
    "suspense": {
        "target": 0.90,
        "weight": 5,
        "mode": "desired"
    },
    "complexity": {
        "target": 0.80,
        "weight": 4,
        "mode": "desired"
    },
    "pacing": {
        "target": 0.80,
        "weight": 2,
        "mode": "desired"
    },
    "romance": {
        "weight": 5,
        "mode": "avoid"
    },
    "humor": {
        "weight": 0,
        "mode": "neutral"
    }
}


# Hard constraints: minimum acceptable attribute values
constraints = {
    "suspense": 0.70,
    "complexity": 0.60,
    "pacing": 0.50
}


def calculate_score(movie):
    total_score = 0
    total_weight = 0

    for attribute, preference in preferences.items():

        weight = preference["weight"]
        mode = preference["mode"]

        # Ignore neutral attributes
        if mode == "neutral" or weight == 0:
            continue

        movie_value = movie[attribute]

        if pd.isna(movie_value):
            continue

        if mode == "desired":
            target = preference["target"]
            attribute_score = 1 - abs(movie_value - target)

        elif mode == "avoid":
            attribute_score = 1 - movie_value

        else:
            raise ValueError(f"Unknown preference mode: {mode}")

        total_score += weight * attribute_score
        total_weight += weight

    if total_weight == 0:
        return None

    return total_score / total_weight



def satisfies_constraints(movie):

    for attribute, minimum_value in constraints.items():

        movie_value = movie[attribute]

        # Reject missing values
        if pd.isna(movie_value):
            return False

        # Reject movies below the minimum
        if movie_value < minimum_value:
            return False

    return True

# Explanation function


def explain_recommendation(movie):

    reasons = []

    for attribute, preference in preferences.items():

        mode = preference["mode"]
        weight = preference["weight"]

        if mode == "neutral" or weight == 0:
            continue

        movie_value = movie[attribute]

        if pd.isna(movie_value):
            continue

        if mode == "desired":

            target = preference["target"]
            difference = abs(movie_value - target)

            if difference <= 0.15:
                status = "Strong match"
            elif difference <= 0.30:
                status = "Partial match"
            else:
                status = "Weak match"

            reasons.append(
                f"{status}: {attribute} ({movie_value:.2f}, target {target:.2f})"
            )

        elif mode == "avoid":

            if movie_value <= 0.20:
                status = "Good: low"
            elif movie_value <= 0.50:
                status = "Moderate"
            else:
                status = "Poor: high"

            reasons.append(
                f"{status} {attribute} ({movie_value:.2f})"
            )

    return reasons



# First, calculate weighted scores
df["recommendation_score"] = df.apply(
    calculate_score,
    axis=1
)

# Apply hard constraints
eligible_movies = df[
    df.apply(satisfies_constraints, axis=1)
].copy()

# Rank only eligible movies
ranked_movies = eligible_movies.sort_values(
    by="recommendation_score",
    ascending=False
)

print(f"\nTotal movies: {len(df)}")
print(f"Eligible movies: {len(eligible_movies)}")
print(f"Filtered out: {len(df) - len(eligible_movies)}")


print("\nTop recommendations:\n")

for _, movie in ranked_movies.head(10).iterrows():

    print(
        f"\n{movie['title']} ({movie['year']}) "
        f"-> {movie['recommendation_score']:.3f}"
    )

    reasons = explain_recommendation(movie)

    print("Why recommended:")

    for reason in reasons:
        print(f"  - {reason}")

