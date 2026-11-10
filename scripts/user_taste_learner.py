
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)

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

# Initialise a new user's taste profile
user_profile = {
    attribute: 0.50
    for attribute in attributes
}

#Learning function

def update_preference(user_profile, movie, feedback, learning_rate=0.20):

    for attribute in attributes:

        old_preference = user_profile[attribute]
        movie_value = movie[attribute]

        # Positive feedback: move towards movie attributes
        if feedback == "like":
            new_preference = old_preference + learning_rate * (
                movie_value - old_preference
            )

        # Negative feedback: move away from movie attributes
        elif feedback == "dislike":
            new_preference = old_preference + learning_rate * (
                (1 - movie_value) - old_preference
            )

        else:
            raise ValueError("Feedback must be like or dislike")

        user_profile[attribute] = max(
            0, min(1, new_preference)
        )

    return user_profile







# updation from ratings

def update_from_rating(
    user_profile,
    movie,
    rating,
    learning_rate=0.20
):
    if not 1 <= rating <= 5:
        raise ValueError("Rating must be between 1 and 5")

    signal = (rating - 3) / 2

    for attribute in attributes:

        old_value = user_profile[attribute]
        movie_value = movie[attribute]

        new_value = old_value + (
            learning_rate * signal *
            (movie_value - old_value)
        )

        user_profile[attribute] = max(
            0.0, min(1.0, new_value)
        )

    return user_profile



# Start with a fresh user profile
user_profile = {
    attribute: 0.50
    for attribute in attributes
}

# Select 96 (movie ID 10)
movie = df[df["movie_id"] == 10].iloc[0]

print("\nBefore rating 96:")
print(user_profile)

# Simulate a 5-star rating
user_profile = update_from_rating(
    user_profile,
    movie,
    rating=5
)

print("\nAfter rating 96:")
print(user_profile)
