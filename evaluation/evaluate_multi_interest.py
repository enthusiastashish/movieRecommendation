
import json
import pandas as pd

from pathlib import Path
from sklearn.cluster import KMeans

from scripts.recommendation_core import (
    ATTRIBUTES,
    calculate_attribute_weights,
    calculate_compatibility
)

from scripts.user_taste_learner import update_from_rating


# ============================================================
# 1. PROJECT SETUP
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT / "data" / "processed" / "movie_dataset.csv"
HISTORY_PATH = ROOT / "data" / "processed" / "rating_history.json"

N_CLUSTERS = 2
ALPHA = 0.30
K = 5


def load_data():

    movies = pd.read_csv(DATASET_PATH)

    with open(HISTORY_PATH, "r") as file:
        rating_history = json.load(file)

    return movies, rating_history


# ============================================================
# 2. GLOBAL USER PROFILE
# ============================================================

def build_global_profile(training_history, movies):

    profile = {
        attribute: 0.5
        for attribute in ATTRIBUTES
    }

    for record in training_history:

        movie_id = record["movie_id"]

        matching_movie = movies[
            movies["movie_id"] == movie_id
        ]

        if matching_movie.empty:
            continue

        movie = matching_movie.iloc[0]

        update_from_rating(
            profile,
            movie,
            record["rating"]
        )

    return profile


# ============================================================
# 3. BUILD POSITIVE MOVIE CLUSTERS
# ============================================================

def build_movie_clusters(training_history, movies):

    positive_ratings = [
        record for record in training_history
        if record["rating"] >= 4
    ]

    positive_movie_ids = [
        record["movie_id"]
        for record in positive_ratings
    ]

    positive_movies = movies[
        movies["movie_id"].isin(positive_movie_ids)
    ].copy()

    if positive_movies.empty:
        return positive_movies

    n_clusters = min(
        N_CLUSTERS,
        len(positive_movies)
    )

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    positive_movies["cluster"] = kmeans.fit_predict(
        positive_movies[ATTRIBUTES]
    )

    return positive_movies


# ============================================================
# 4. INTEREST PROFILE METHOD A: CLUSTER CENTRES
# ============================================================

def build_centroid_interest_profiles(
    training_history,
    movies
):

    positive_movies = build_movie_clusters(
        training_history,
        movies
    )

    if positive_movies.empty:
        return {}

    profiles = {}

    for cluster_id in sorted(
        positive_movies["cluster"].unique()
    ):

        cluster_movies = positive_movies[
            positive_movies["cluster"] == cluster_id
        ]

        profiles[cluster_id] = {
            "attributes": (
                cluster_movies[ATTRIBUTES]
                .mean()
                .to_dict()
            ),

            "movie_count": len(cluster_movies),

            "movie_ids": (
                cluster_movies["movie_id"].tolist()
            )
        }

    return profiles


# ============================================================
# 5. INTEREST PROFILE METHOD B: RATING-LEARNED
# ============================================================

def build_rating_learned_interest_profiles(
    training_history,
    movies
):

    positive_movies = build_movie_clusters(
        training_history,
        movies
    )

    if positive_movies.empty:
        return {}

    profiles = {}

    for cluster_id in sorted(
        positive_movies["cluster"].unique()
    ):

        cluster_movies = positive_movies[
            positive_movies["cluster"] == cluster_id
        ]

        cluster_movie_ids = set(
            cluster_movies["movie_id"]
        )

        # Start with a neutral profile.
        profile = {
            attribute: 0.5
            for attribute in ATTRIBUTES
        }

        # Preserve the original rating-history order.
        for record in training_history:

            movie_id = record["movie_id"]

            if movie_id not in cluster_movie_ids:
                continue

            matching_movie = movies[
                movies["movie_id"] == movie_id
            ]

            if matching_movie.empty:
                continue

            movie = matching_movie.iloc[0]

            update_from_rating(
                profile,
                movie,
                record["rating"]
            )

        profiles[cluster_id] = {
            "attributes": profile,

            "movie_count": len(cluster_movies),

            "movie_ids": (
                cluster_movies["movie_id"].tolist()
            )
        }

    return profiles


# ============================================================
# 6. COMPATIBILITY SCORING
# ============================================================

def calculate_global_score(movie, global_profile):

    weights = calculate_attribute_weights(
        global_profile
    )

    return calculate_compatibility(
        movie,
        global_profile,
        weights
    )


def calculate_best_interest_score(
    movie,
    interest_profiles
):

    if not interest_profiles:
        return 0.0

    scores = []

    for profile in interest_profiles.values():

        attributes = profile["attributes"]

        weights = calculate_attribute_weights(
            attributes
        )

        score = calculate_compatibility(
            movie,
            attributes,
            weights
        )

        scores.append(score)

    # Best match across the available interests.
    return max(scores)


def calculate_combined_score(
    global_score,
    interest_score,
    alpha=ALPHA
):

    return (
        alpha * global_score
        + (1 - alpha) * interest_score
    )


# ============================================================
# 7. RANKING
# ============================================================

def get_movie_ranks(
    candidates,
    score_column,
    held_out_id
):

    ranked = candidates.sort_values(
        by=score_column,
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    positions = ranked.index[
        ranked["movie_id"] == held_out_id
    ].tolist()

    if not positions:
        return None

    return positions[0] + 1


# ============================================================
# 8. LEAVE-ONE-OUT EVALUATION
# ============================================================

def evaluate_multi_interest(
    rating_history,
    movies,
    alpha=ALPHA
):

    results = []

    for held_out in rating_history:

        held_out_id = held_out["movie_id"]

        # ----------------------------------------------------
        # A. Separate training and test data
        # ----------------------------------------------------

        training_history = [
            record for record in rating_history
            if record["movie_id"] != held_out_id
        ]

        rated_movie_ids = {
            record["movie_id"]
            for record in training_history
        }

        # ----------------------------------------------------
        # B. Rebuild global profile
        # ----------------------------------------------------

        global_profile = build_global_profile(
            training_history,
            movies
        )

        # ----------------------------------------------------
        # C. Rebuild both interest-profile approaches
        # ----------------------------------------------------

        centroid_profiles = build_centroid_interest_profiles(
            training_history,
            movies
        )

        learned_profiles = build_rating_learned_interest_profiles(
            training_history,
            movies
        )

        # ----------------------------------------------------
        # D. Build candidate set
        # ----------------------------------------------------

        candidates = movies[
            ~movies["movie_id"].isin(rated_movie_ids)
        ].copy()

        # ----------------------------------------------------
        # E. Global-only scores
        # ----------------------------------------------------

        candidates["global_score"] = candidates.apply(
            lambda movie: calculate_global_score(
                movie,
                global_profile
            ),
            axis=1
        )

        # ----------------------------------------------------
        # F. Centroid interest scores
        # ----------------------------------------------------

        candidates["centroid_interest_score"] = (
            candidates.apply(
                lambda movie: calculate_best_interest_score(
                    movie,
                    centroid_profiles
                ),
                axis=1
            )
        )

        # ----------------------------------------------------
        # G. Rating-learned interest scores
        # ----------------------------------------------------

        candidates["learned_interest_score"] = (
            candidates.apply(
                lambda movie: calculate_best_interest_score(
                    movie,
                    learned_profiles
                ),
                axis=1
            )
        )

        # ----------------------------------------------------
        # H. Combined centroid scores
        # ----------------------------------------------------

        candidates["combined_centroid_score"] = (
            alpha * candidates["global_score"]
            + (1 - alpha) * candidates["centroid_interest_score"]
        )

        # ----------------------------------------------------
        # I. Combined rating-learned scores
        # ----------------------------------------------------

        candidates["combined_learned_score"] = (
            alpha * candidates["global_score"]
            + (1 - alpha) * candidates["learned_interest_score"]
        )

        # ----------------------------------------------------
        # J. Calculate held-out movie ranks
        # ----------------------------------------------------

        result = {
            "movie_id": held_out_id,
            "rating": held_out["rating"]
        }

        model_columns = {
            "global": "global_score",

            "centroid_interest": "centroid_interest_score",

            "learned_interest": "learned_interest_score",

            "combined_centroid": "combined_centroid_score",

            "combined_learned": "combined_learned_score"
        }

        for model_name, score_column in model_columns.items():

            result[f"{model_name}_rank"] = get_movie_ranks(
                candidates,
                score_column,
                held_out_id
            )

        results.append(result)

    return results


# ============================================================
# 9. EVALUATION METRICS
# ============================================================

def calculate_metrics(results, model_name, k=K):

    relevant_results = [
        result for result in results
        if result["rating"] >= 4
    ]

    total_relevant = len(relevant_results)

    if total_relevant == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "hit_rate": 0.0,
            "ndcg": 0.0
        }

    rank_key = f"{model_name}_rank"

    hits = [
        result for result in relevant_results
        if result[rank_key] is not None
        and result[rank_key] <= k
    ]

    hit_count = len(hits)

    precision = hit_count / (
        total_relevant * k
    )

    recall = hit_count / total_relevant

    # In this leave-one-out setup, each fold has
    # exactly one held-out target.
    hit_rate = recall

    dcg = sum(
        1 / __import__("math").log2(
            result[rank_key] + 1
        )
        for result in hits
    )

    ndcg = dcg / total_relevant

    return {
        "precision": precision,
        "recall": recall,
        "hit_rate": hit_rate,
        "ndcg": ndcg
    }


# ============================================================
# 10. DISPLAY RESULTS
# ============================================================

def display_ranking_results(results, movies):

    print("\n" + "=" * 75)
    print("MULTI-INTEREST LEAVE-ONE-OUT RESULTS")
    print("=" * 75)

    for result in results:

        matching_movie = movies[
            movies["movie_id"] == result["movie_id"]
        ]

        title = matching_movie.iloc[0]["title"]

        print(
            f"\n{title:22} "
            f"Rating: {result['rating']} | "
            f"Global: {result['global_rank']:2} | "
            f"Centroid: {result['centroid_interest_rank']:2} | "
            f"Learned: {result['learned_interest_rank']:2} | "
            f"Combined C: {result['combined_centroid_rank']:2} | "
            f"Combined L: {result['combined_learned_rank']:2}"
        )


def display_metrics(results):

    models = [
        "global",
        "centroid_interest",
        "learned_interest",
        "combined_centroid",
        "combined_learned"
    ]

    model_labels = {
        "global": "Global-only",
        "centroid_interest": "Centroid interest",
        "learned_interest": "Rating-learned interest",
        "combined_centroid": "Combined centroid",
        "combined_learned": "Combined rating-learned"
    }

    print("\n" + "=" * 75)
    print(f"EVALUATION METRICS (K={K})")
    print("=" * 75)

    print(
        f"{'Model':28}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'Hit Rate':>11}"
        f"{'NDCG':>10}"
    )

    print("-" * 75)

    for model in models:

        metrics = calculate_metrics(
            results,
            model,
            K
        )

        print(
            f"{model_labels[model]:28}"
            f"{metrics['precision']:>12.3f}"
            f"{metrics['recall']:>10.3f}"
            f"{metrics['hit_rate']:>11.3f}"
            f"{metrics['ndcg']:>10.3f}"
        )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("Loading movie dataset and rating history...")

    movies, rating_history = load_data()

    print(f"Movies in catalogue: {len(movies)}")
    print(f"Recorded ratings: {len(rating_history)}")

    print("\nRunning leave-one-out evaluation...")

    results = evaluate_multi_interest(
        rating_history,
        movies,
        alpha=ALPHA
    )

    display_ranking_results(
        results,
        movies
    )

    display_metrics(results)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
