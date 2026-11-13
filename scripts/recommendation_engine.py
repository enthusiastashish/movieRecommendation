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

#function to combine preferences from user profile and session preferences
def combine_preferences(user_profile, attribute_weights, session_preferences):

    combined_profile = user_profile.copy()
    combined_weights = attribute_weights.copy()

    for attribute, session in session_preferences.items():

        learned_weight = attribute_weights[attribute]
        session_weight = session["weight"]

        total_weight = learned_weight + session_weight

        if total_weight == 0:
            continue

        learned_value = user_profile[attribute]
        session_value = session["target"]

        combined_profile[attribute] = (
            learned_weight * learned_value +
            session_weight * session_value
        ) / total_weight

        combined_weights[attribute] = total_weight

    return combined_profile, combined_weights

#session preference input function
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
        "darkness"
    ]

    for attribute in attributes_to_configure:

        value = input(
            f"Desired {attribute} (0-1): "
        ).strip()

        # Blank means no session preference
        if value == "":
            continue

        try:
            value = float(value)

            if not 0 <= value <= 1:
                print("Enter a value between 0 and 1. Skipping.")
                continue

            session_preferences[attribute] = {
                "target": value,
                "weight": 3
            }

        except ValueError:
            print("Invalid input. Skipping this attribute.")

    return session_preferences

#session based preferences
session_preferences = get_session_preferences()

#constrain input function
def get_session_constraints():

    constraints = {}

    print("\nConfigure movie restrictions")
    print("Leave blank to skip an attribute.\n")

    attributes_to_configure = [
        "romance",
        "darkness",
        "violence",
        "suspense",
        "pacing"
    ]

    for attribute in attributes_to_configure:

        rule = {}

        minimum = input(
            f"Minimum allowed {attribute} (0-1): "
        ).strip()

        maximum = input(
            f"Maximum allowed {attribute} (0-1): "
        ).strip()

        try:

            if minimum != "":
                minimum = float(minimum)

                if not 0 <= minimum <= 1:
                    print("Invalid minimum. Skipping attribute.")
                    continue

                rule["min"] = minimum

            if maximum != "":
                maximum = float(maximum)

                if not 0 <= maximum <= 1:
                    print("Invalid maximum. Skipping attribute.")
                    continue

                rule["max"] = maximum

            # Validate after converting both inputs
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

#  constraints: movies violating these rules are excluded
constraints = get_session_constraints()

attribute_weights = calculate_attribute_weights(user_profile)
combined_profile, combined_weights = combine_preferences(
    user_profile,
    attribute_weights,
    session_preferences
)

#to test
print("\nCombined Session Preferences:\n")

for attribute in session_preferences:
    print(
        f"{attribute}: "
        f"{combined_profile[attribute]:.3f} "
        f"(learned: {user_profile[attribute]:.3f})"
    )


print("\nLearned Attribute Weights:\n")

for attribute, weight in attribute_weights.items():

    print(f"{attribute}: {weight:.3f}")

print("\nCombined Attribute Weights:\n")

for attribute, weight in combined_weights.items():
    print(f"{attribute}: {weight:.3f}")



#constraint-checking function
def satisfies_constraints(movie, constraints):

    for attribute, rule in constraints.items():

        movie_value = float(movie[attribute])

        if "min" in rule and movie_value < rule["min"]:
            return False

        if "max" in rule and movie_value > rule["max"]:
            return False

    return True

#function to calculate compatibility score between a movie and the user's taste profile

def calculate_compatibility(movie, combined_profile, combined_weights):

    weighted_score = 0
    total_weight = 0

    for attribute in attributes:

        movie_value = float(movie[attribute])
        user_value = float(combined_profile[attribute])

        weight = combined_weights[attribute]

        compatibility = 1 - abs(movie_value - user_value)

        weighted_score += weight * compatibility
        total_weight += weight

    if total_weight == 0:
        return 0

    return weighted_score / total_weight

#Explanation function
def explain_recommendation(
    movie,
    combined_profile,
    combined_weights,
    session_preferences
):

    contributions = []

    for attribute in attributes:

        movie_value = float(movie[attribute])
        user_value = float(combined_profile[attribute])
        weight = combined_weights[attribute]

        compatibility = 1 - abs(movie_value - user_value)

        contribution = weight * compatibility

        # Identify the source of the preference
        if attribute in session_preferences:
            preference_source = "Session + long-term"
        else:
            preference_source = "Long-term"

        contributions.append({
            "attribute": attribute,
            "movie_value": movie_value,
            "user_value": user_value,
            "compatibility": compatibility,
            "contribution": contribution,
            "source": preference_source
        })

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


#temp diagnostics

# Constraint diagnostics
print("\nConstraint diagnostics:")

relaxation_results = {}

for attribute, rule in constraints.items():

    # Count movies satisfying this individual restriction
    mask = pd.Series(True, index=unrated_movies.index)

    if "min" in rule:
        mask &= unrated_movies[attribute] >= rule["min"]

    if "max" in rule:
        mask &= unrated_movies[attribute] <= rule["max"]

    passing = mask.sum()

    print(
        f"{attribute}: {passing}/{len(unrated_movies)} "
        f"movies satisfy {rule}"
    )

    # Test what happens if this entire restriction is removed
    relaxed_constraints = {
        key: value
        for key, value in constraints.items()
        if key != attribute
    }

    relaxed_movies = unrated_movies[
        unrated_movies.apply(
            lambda movie: satisfies_constraints(
                movie,
                relaxed_constraints
            ),
            axis=1
        )
    ]

    relaxation_results[attribute] = len(relaxed_movies)


# Suggest the most useful restriction to relax
print("\nSuggested relaxation:")

if not constraints:
    print("No restrictions were applied.")

elif relaxation_results:

    best_option = max(
        relaxation_results,
        key=relaxation_results.get
    )

    if relaxation_results[best_option] > 0:
        print(
            f"Consider relaxing the {best_option} restriction."
        )

        print(
            f"This would make "
            f"{relaxation_results[best_option]} movies eligible."
        )
    else:
        print(
            "No single restriction relaxation produces recommendations."
        )

#end of temporary diagnostics


# Stop if no movies satisfy the selected restrictions
if eligible_movies.empty:
    print(
        "\nNo movies satisfy all your restrictions. "
        "Try relaxing one or more constraints."
    )
    raise SystemExit


# Calculate scores using long-term preferences
eligible_movies["old_score"] = eligible_movies.apply(
    lambda movie: calculate_compatibility(
        movie, user_profile, attribute_weights
    ),
    axis=1
)

# Calculate scores using combined session preferences
eligible_movies["recommendation_score"] = eligible_movies.apply(
    lambda movie: calculate_compatibility(
        movie, combined_profile, combined_weights
    ),
    axis=1
)

# Compare both ranking systems
comparison = eligible_movies[
    ["title", "old_score", "recommendation_score"]
].sort_values(
    "recommendation_score",
    ascending=False
)

print("\nOld vs Session-Based Rankings:\n")
print(comparison.head(10).to_string(index=False))

recommendations = eligible_movies.sort_values(
    by="recommendation_score",
    ascending=False
)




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
        combined_profile,
        combined_weights,
        session_preferences,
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
            f"- {match_level} for {attribute} "
            f"[{item['source']}]: "
            f"movie={item['movie_value']:.2f}, "
            f"your preference={preference:.2f} "
            f"({direction})"
        )