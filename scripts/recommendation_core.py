ATTRIBUTES = [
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


def calculate_attribute_weights(user_profile):
    weights = {}

    for attribute in ATTRIBUTES:
        preference = float(user_profile[attribute])
        weight = 2 * abs(preference - 0.5)
        weights[attribute] = weight

    return weights

def calculate_compatibility(movie, user_profile, attribute_weights):

    weighted_score = 0
    total_weight = 0

    for attribute in ATTRIBUTES:

        movie_value = float(movie[attribute])
        user_value = float(user_profile[attribute])
        weight = attribute_weights[attribute]

        compatibility = 1 - abs(movie_value - user_value)

        weighted_score += weight * compatibility
        total_weight += weight

    if total_weight == 0:
        return 0

    return weighted_score / total_weight

def satisfies_constraints(movie, constraints):

    for attribute, rule in constraints.items():

        movie_value = float(movie[attribute])

        if "min" in rule and movie_value < rule["min"]:
            return False

        if "max" in rule and movie_value > rule["max"]:
            return False

    return True


def rank_movies(
    movies,
    user_profile,
    attribute_weights,
    rated_movie_ids=None,
    constraints=None
):

    if rated_movie_ids is None:
        rated_movie_ids = set()

    if constraints is None:
        constraints = {}

    # Exclude movies already rated
    candidates = movies[
        ~movies["movie_id"].isin(rated_movie_ids)
    ].copy()

    # Apply hard constraints
    eligible_movies = candidates[
        candidates.apply(
            lambda movie: satisfies_constraints(
                movie,
                constraints
            ),
            axis=1
        )
    ].copy()

    # Calculate compatibility scores
    eligible_movies["recommendation_score"] = (
        eligible_movies.apply(
            lambda movie: calculate_compatibility(
                movie,
                user_profile,
                attribute_weights
            ),
            axis=1
        )
    )

    # Sort from highest to lowest compatibility
    recommendations = eligible_movies.sort_values(
        by="recommendation_score",
        ascending=False
    ).reset_index(drop=True)

    return recommendations
