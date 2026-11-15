import json
import pandas as pd
from sklearn.cluster import KMeans

from pathlib import Path
from scripts.recommendation_core import (
    ATTRIBUTES,
    calculate_attribute_weights,
    calculate_compatibility,
    rank_movies
)
from scripts.user_taste_learner import update_from_rating

ROOT = Path(__file__).resolve().parent.parent

movies = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)

with open(
    ROOT / "data" / "processed" / "rating_history.json",
    "r"
) as file:
    rating_history = json.load(file)

#experiment
positive_ratings = [
    record for record in rating_history
    if record["rating"] >= 4
]

positive_movie_ids = [
    record["movie_id"] for record in positive_ratings
]

positive_movies = movies[
    movies["movie_id"].isin(positive_movie_ids)
].copy()

X = positive_movies[ATTRIBUTES]

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

positive_movies["cluster"] = kmeans.fit_predict(X)

print("\nMovie Interest Clusters:\n")

for cluster_id in sorted(positive_movies["cluster"].unique()):
    cluster_movies = positive_movies[
        positive_movies["cluster"] == cluster_id
    ]

    print(f"\nCluster {cluster_id}:")

    for title in cluster_movies["title"]:
        print(f"- {title}")    


print("\nCluster Centres:\n")

centres = pd.DataFrame(
    kmeans.cluster_centers_,
    columns=ATTRIBUTES
)

for cluster_id, centre in centres.iterrows():

    print(f"\nCluster {cluster_id}:")

    for attribute, value in centre.items():
        print(f"{attribute:22} {value:.3f}")

print("\nInterest Profiles:\n")

interest_profiles = {}

for cluster_id, centre in centres.iterrows():

    cluster_movies = positive_movies[
        positive_movies["cluster"] == cluster_id
    ]

    profile = {
        "attributes": centre.to_dict(),
        "movie_count": len(cluster_movies),
        "movie_ids": cluster_movies["movie_id"].tolist()
    }

    interest_profiles[cluster_id] = profile

    print(f"\nInterest Profile {cluster_id}:")
    print("Movies:", profile["movie_count"])
    print("Movie IDs:", profile["movie_ids"])

    for attribute, value in profile["attributes"].items():
        print(f"{attribute:22} {value:.3f}")


def calculate_interest_scores(movie, interest_profiles):

    scores = {}

    for cluster_id, profile in interest_profiles.items():

        attributes = profile["attributes"]

        weights = calculate_attribute_weights(attributes)

        score = calculate_compatibility(
            movie,
            attributes,
            weights
        )

        scores[cluster_id] = score

    return scores

#test
test_movie = movies[
    movies["title"].str.contains("Kahaani", case=False, na=False)
].iloc[0]

scores = calculate_interest_scores(
    test_movie,
    interest_profiles
)

print("\nInterest Compatibility for", test_movie["title"])

for cluster_id, score in scores.items():
    print(f"Profile {cluster_id}: {score:.4f}")


def rank_for_each_interest(movies, interest_profiles, rated_movie_ids):

    interest_rankings = {}

    for cluster_id, profile in interest_profiles.items():

        attributes = profile["attributes"]

        weights = calculate_attribute_weights(attributes)

        recommendations = rank_movies(
            movies,
            attributes,
            weights,
            rated_movie_ids=rated_movie_ids
        )

        interest_rankings[cluster_id] = recommendations

    return interest_rankings

#test2
rated_movie_ids = set(positive_movie_ids)

interest_rankings = rank_for_each_interest(
    movies,
    interest_profiles,
    rated_movie_ids
)

for cluster_id, recommendations in interest_rankings.items():

    print(f"\nTop Recommendations for Profile {cluster_id}:")

    print(
        recommendations[
            ["title", "recommendation_score"]
        ].head(5).to_string(index=False)
    )

def build_global_profile(rating_history, movies):

    profile = {
        attribute: 0.5
        for attribute in ATTRIBUTES
    }

    for record in rating_history:

        movie = movies[
            movies["movie_id"] == record["movie_id"]
        ].iloc[0]

        update_from_rating(
            profile,
            movie,
            record["rating"]
        )

    return profile    

global_profile = build_global_profile(
    rating_history,
    movies
)

print("\nGlobal User Profile:\n")

for attribute, value in global_profile.items():
    print(f"{attribute:22} {value:.3f}")