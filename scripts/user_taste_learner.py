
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
def update_from_rating(user_profile, movie, rating, learning_rate=0.20):

    if not 1 <= rating <= 5:
        raise ValueError("Rating must be between 1 and 5")

    # Neutral rating: no learning
    if rating == 3:
        return user_profile

    for attribute in attributes:

        old_value = user_profile[attribute]
        movie_value = movie[attribute]

        if rating > 3:
            # Positive feedback: move towards movie attributes
            target = movie_value

        else:
            # Negative feedback: move away from strongly present attributes
            if movie_value <= 0.5:
                continue

            target = 1 - movie_value

        new_value = old_value + learning_rate * (target - old_value)

        user_profile[attribute] = max(0.0, min(1.0, new_value))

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

# Start with a neutral user profile
user_profile = {attribute: 0.50 for attribute in attributes}

# Simulated viewing history: (movie_id, rating)
viewing_history = [
    (3, 5),   # Ratsasan - loved it
    (10, 5),  # 96 - loved it
    (13, 2),  # Hera Pheri - disliked it
    (8, 4)    # Andhadhun - liked it
]

# Process each rating one by one
for movie_id, rating in viewing_history:

    # Find the movie in our dataset
    movie = df[df["movie_id"] == movie_id].iloc[0]

    print(f"\nProcessing: {movie['title']} ({rating}/5)")

    # Update the same profile
    user_profile = update_from_rating(
        user_profile,
        movie,
        rating
    )

    print("Updated preferences:")
    for attribute, value in user_profile.items():
        print(f"{attribute}: {value:.3f}")

print("\nFinal user profile:")
for attribute, value in user_profile.items():
    print(f"{attribute}: {value:.3f}")