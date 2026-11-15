
import json
import math
import pandas as pd
from pathlib import Path

from scripts.recommendation_core import (
    ATTRIBUTES,
    calculate_attribute_weights,
    rank_movies
)

from scripts.user_taste_learner import update_from_rating


ROOT = Path(__file__).resolve().parent.parent

# Load movie catalogue
movies = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)

# Load rating history
with open(
    ROOT / "data" / "processed" / "rating_history.json",
    "r"
) as file:
    rating_history = json.load(file)



def build_profile_from_history(training_history, movies):

    # Start with a neutral profile
    profile = {
        attribute: 0.5
        for attribute in ATTRIBUTES
    }

    # Replay ratings in their original order
    for record in training_history:

        movie_matches = movies[
            movies["movie_id"] == record["movie_id"]
        ]

        if movie_matches.empty:
            raise ValueError(
                f"Movie ID {record['movie_id']} not found."
            )

        movie = movie_matches.iloc[0]

        update_from_rating(
            profile,
            movie,
            record["rating"]
        )

    return profile



def leave_one_out_evaluation(rating_history, movies):

    results = []

    for index, held_out in enumerate(rating_history):

        # All ratings except the one being tested
        training_history = [
            record
            for i, record in enumerate(rating_history)
            if i != index
        ]

        # Reconstruct profile without the held-out movie
        profile = build_profile_from_history(
            training_history,
            movies
        )

        # Calculate weights from reconstructed profile
        weights = calculate_attribute_weights(profile)

        # Only training movies should be excluded
        rated_movie_ids = {
            record["movie_id"]
            for record in training_history
        }

        # Generate recommendations
        ranked_movies = rank_movies(
            movies,
            profile,
            weights,
            rated_movie_ids
        )

        # Find the held-out movie in the ranking
        target_id = held_out["movie_id"]

        target_position = ranked_movies.index[
            ranked_movies["movie_id"] == target_id
        ]

        if len(target_position) == 0:
            rank = None
            score = None
        else:
            rank = int(target_position[0]) + 1
            score = float(
                ranked_movies.iloc[rank - 1]["recommendation_score"]
            )

        results.append({
            "movie_id": target_id,
            "rating": held_out["rating"],
            "rank": rank,
            "score": score
        })

    return results


# Run evaluation
results = leave_one_out_evaluation(
    rating_history,
    movies
)

print("\nLeave-One-Out Evaluation Results:\n")

for result in results:
    movie = movies[
        movies["movie_id"] == result["movie_id"]
    ].iloc[0]

    print(
        f"{movie['title']} | "
        f"Rating: {result['rating']} | "
        f"Rank: {result['rank']} | "
        f"Score: {result['score']}"
    )






def precision_at_k(results, k=5):

    relevant = [
        result for result in results
        if result["rating"] >= 4
    ]

    if not relevant:
        return 0

    hits = sum(
        1 for result in relevant
        if result["rank"] is not None
        and result["rank"] <= k
    )

    return hits / (len(relevant) * k)


def recall_at_k(results, k=5):

    relevant = [
        result for result in results
        if result["rating"] >= 4
    ]

    if not relevant:
        return 0

    hits = sum(
        1 for result in relevant
        if result["rank"] is not None
        and result["rank"] <= k
    )

    return hits / len(relevant)


def hit_rate_at_k(results, k=5):

    relevant = [
        result for result in results
        if result["rating"] >= 4
    ]

    if not relevant:
        return 0

    hits = sum(
        1 for result in relevant
        if result["rank"] is not None
        and result["rank"] <= k
    )

    return hits / len(relevant)


def ndcg_at_k(results, k=5):

    relevant = [
        result for result in results
        if result["rating"] >= 4
    ]

    if not relevant:
        return 0

    total_gain = 0

    for result in relevant:

        rank = result["rank"]

        if rank is not None and rank <= k:
            total_gain += 1 / math.log2(rank + 1)

    return total_gain / len(relevant)


print("\nEvaluation Metrics:\n")

print(f"Precision@5: {precision_at_k(results):.3f}")
print(f"Recall@5:    {recall_at_k(results):.3f}")
print(f"Hit Rate@5:  {hit_rate_at_k(results):.3f}")
print(f"NDCG@5:      {ndcg_at_k(results):.3f}")

def inspect_held_out_profile(target_movie_id):

    training_history = [
        record for record in rating_history
        if record["movie_id"] != target_movie_id
    ]

    profile = build_profile_from_history(
        training_history,
        movies
    )

    print(f"\nProfile without movie ID {target_movie_id}:\n")

    for attribute, value in profile.items():
        print(f"{attribute}: {value:.3f}")


# Inspect Ratsasan and 96
inspect_held_out_profile(3)
inspect_held_out_profile(10)

#diagnostic function

def inspect_movie_match(target_movie_id):

    training_history = [
        record for record in rating_history
        if record["movie_id"] != target_movie_id
    ]

    profile = build_profile_from_history(
        training_history,
        movies
    )

    weights = calculate_attribute_weights(profile)

    movie = movies[
        movies["movie_id"] == target_movie_id
    ].iloc[0]

    print(f"\n{'=' * 55}")
    print(f"Movie: {movie['title']}")
    print(f"{'=' * 55}")

    total_weight = 0
    weighted_score = 0

    for attribute in ATTRIBUTES:

        movie_value = float(movie[attribute])
        user_value = float(profile[attribute])
        weight = weights[attribute]

        compatibility = 1 - abs(movie_value - user_value)

        contribution = weight * compatibility

        weighted_score += contribution
        total_weight += weight

        print(
            f"{attribute:22} "
            f"Movie: {movie_value:.2f} | "
            f"Profile: {user_value:.2f} | "
            f"Weight: {weight:.3f} | "
            f"Match: {compatibility:.3f}"
        )

    final_score = weighted_score / total_weight

    print(f"\nFinal compatibility: {final_score:.4f}")


inspect_movie_match(3)
inspect_movie_match(10)


def compare_annotation_scenarios():

    scenarios = {
        "Current label (0.10)": 0.10,
        "Alternative label (0.30)": 0.30
    }

    scenario_results = {}

    for scenario_name, suspense_value in scenarios.items():

        # Create an independent copy of the dataset
        scenario_movies = movies.copy()

        # Modify only the suspense label for 96
        scenario_movies.loc[
            scenario_movies["movie_id"] == 10,
            "suspense"
        ] = suspense_value

        # Run the complete evaluation
        results = leave_one_out_evaluation(
            rating_history,
            scenario_movies
        )

        scenario_results[scenario_name] = results

    print("\nAnnotation Sensitivity Analysis\n")

    for scenario_name, results in scenario_results.items():

        print(f"\n{scenario_name}")

        for result in results:

            movie = movies[
                movies["movie_id"] == result["movie_id"]
            ].iloc[0]

            print(
                f"{movie['title']}: "
                f"Rank {result['rank']}"
            )


compare_annotation_scenarios()