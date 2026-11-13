import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load movie catalogue
df = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)

# Load learned user profile
with open(
    ROOT / "data" / "processed" / "user_profile.json",
    "r"
) as file:
    user_profile = json.load(file)

# Load rating history
with open(
    ROOT / "data" / "processed" / "rating_history.json",
    "r"
) as file:
    rating_history = json.load(file)

attributes = [
    "suspense",
    "complexity",
    "pacing",
    "emotional_intensity",
    "humor",
    "romance",
    "action",
    "violence",
    "realism",
    "character_depth",
    "mystery",
    "darkness"
]
#weighting logic
def calculate_attribute_weights(user_profile):

    weights = {}

    for attribute in attributes:

        preference = float(user_profile[attribute])

        weight = 2 * abs(preference - 0.5)

        weights[attribute] = weight

    return weights


attribute_weights = calculate_attribute_weights(user_profile)

print("\nLearned Attribute Weights:\n")

for attribute, weight in attribute_weights.items():

    print(f"{attribute}: {weight:.3f}")

#function to calculate compatibility score between a movie and the user's taste profile
def calculate_compatibility(movie, user_profile, attribute_weights):

    weighted_score = 0
    total_weight = 0

    for attribute in attributes:

        movie_value = float(movie[attribute])
        user_value = float(user_profile[attribute])

        weight = attribute_weights[attribute]

        compatibility = 1 - abs(movie_value - user_value)

        weighted_score += weight * compatibility
        total_weight += weight

    if total_weight == 0:
        return 0

    return weighted_score / total_weight

#Filtering watched movies and ranking the rest
rated_movie_ids = {
    record["movie_id"]
    for record in rating_history
}

unrated_movies = df[
    ~df["movie_id"].isin(rated_movie_ids)
].copy()

unrated_movies["recommendation_score"] = (
    unrated_movies.apply(
        lambda movie: calculate_compatibility(
        movie,
        user_profile,
        attribute_weights
        )  ,
        axis=1
    )
)

recommendations = unrated_movies.sort_values(
    by="recommendation_score",
    ascending=False
)

print("\nYour Top 5 Recommendations:\n")

for _, movie in recommendations.head(5).iterrows():

    print(
        f"{movie['title']} ({movie['year']}) "
        f"| {movie['language']} "
        f"| Score: {movie['recommendation_score']:.3f}"
    )