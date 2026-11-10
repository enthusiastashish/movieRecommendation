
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


# Calculate recommendation scores
df["recommendation_score"] = df.apply(
    calculate_score,
    axis=1
)

ranked_movies = df.sort_values(
    by="recommendation_score",
    ascending=False
)

print("\nTop 10 weighted recommendations:\n")

for _, movie in ranked_movies.head(10).iterrows():
    print(
        f"{movie['title']} ({movie['year']}) "
        f"-> {movie['recommendation_score']:.3f}"
    )
