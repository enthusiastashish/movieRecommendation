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

# Hard constraints: movies violating these rules are excluded
constraints = {
    "romance": {
        "max": 0.60
    }
}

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

#constraint-checking function
def satisfies_constraints(movie, constraints):

    for attribute, rule in constraints.items():

        movie_value = float(movie[attribute])

        if "max" in rule and movie_value > rule["max"]:
            return False

        if "min" in rule and movie_value < rule["min"]:
            return False

    return True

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

#Explanation function
def explain_recommendation(movie, user_profile, attribute_weights):

    contributions = []

    for attribute in attributes:

        movie_value = float(movie[attribute])
        user_value = float(user_profile[attribute])
        weight = attribute_weights[attribute]

        compatibility = 1 - abs(movie_value - user_value)

        contribution = weight * compatibility

        contributions.append({
            "attribute": attribute,
            "movie_value": movie_value,
            "user_value": user_value,
            "compatibility": compatibility,
            "contribution": contribution
        })

    # Sort by weighted contribution
    contributions.sort(
        key=lambda item: item["contribution"],
        reverse=True
    )

    return contributions

#Filtering watched movies and ranking the rest
# Exclude movies already rated
rated_movie_ids = {
    record["movie_id"]
    for record in rating_history
}

unrated_movies = df[
    ~df["movie_id"].isin(rated_movie_ids)
].copy()

# Apply hard constraints
eligible_movies = unrated_movies[
    unrated_movies.apply(
        lambda movie: satisfies_constraints(
            movie,
            constraints
        ),
        axis=1
    )
].copy()

filtered_count = len(unrated_movies) - len(eligible_movies)

print(f"\nUnrated movies: {len(unrated_movies)}")
print(f"Excluded by constraints: {filtered_count}")
print(f"Eligible movies: {len(eligible_movies)}")

eligible_movies["recommendation_score"] = (
    eligible_movies.apply(
        lambda movie: calculate_compatibility(
        movie,
        user_profile,
        attribute_weights
        )  ,
        axis=1
    )
)

recommendations = eligible_movies.sort_values(
    by="recommendation_score",
    ascending=False
)


#temporaray
print("\nRomance scores of recommended movies:")

for _, movie in recommendations.head(5).iterrows():
    print(f"{movie['title']}: {movie['romance']}")

print("\nYour Top 5 Recommendations:\n")

for _, movie in recommendations.head(5).iterrows():

    print("\n" + "=" * 55)

    print(
        f"{movie['title']} ({movie['year']})"
    )

    print(f"Language: {movie['language']}")

    print(
        f"Compatibility: "
        f"{movie['recommendation_score']:.3f}"
    )

    explanations = explain_recommendation(
        movie,
        user_profile,
        attribute_weights
    )

    print("\nWhy this movie?")

    for item in explanations[:3]:

        attribute = item["attribute"]
        preference = item["user_value"]
        compatibility = item["compatibility"]

        if compatibility >= 0.85:
            match_level = "Strong match"
        elif compatibility >= 0.65:
            match_level = "Good match"
        else:
            match_level = "Partial match"

        if preference < 0.5:
            direction = "lower"
        else:
            direction = "higher"

        print(
            f"- {match_level} for {attribute}: "
            f"movie={item['movie_value']:.2f}, "
            f"your preference={preference:.2f} "
            f"({direction})"
        )