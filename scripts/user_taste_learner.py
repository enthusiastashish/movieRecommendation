import json
import pandas as pd
from pathlib import Path



ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)
HISTORY_PATH = ROOT / "data" / "processed" / "rating_history.json"

PROFILE_PATH = ROOT / "data" / "processed" / "user_profile.json"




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
PROFILE_PATH = ROOT / "data" / "processed" / "user_profile.json"

def load_profile():
    if PROFILE_PATH.exists():
        with open(PROFILE_PATH, "r") as file:
            return json.load(file)

    return {attribute: 0.50 for attribute in attributes}

# save funtion
def save_profile(user_profile):
    clean_profile = {
        attribute: float(value)
        for attribute, value in user_profile.items()
    }

    with open(PROFILE_PATH, "w") as file:
        json.dump(clean_profile, file, indent=4)

# search movie 
def search_movie(title):

    matches = df[
        df["title"].str.contains(
            title,
            case=False,
            na=False
        )
    ]

    return matches

#interactive rating
def rate_movie():

    while True:

        title = input("\nEnter movie name (or 'exit'): ").strip()

        if title.lower() == "exit":
            break

        if not title:
            print("Please enter a movie name.")
            continue

        matches = search_movie(title)

        if matches.empty:
            print("Movie not found. Try another title.")
            continue

        print("\nMatching movies:")

        for _, movie in matches.iterrows():
            print(
                f"ID: {movie['movie_id']} | "
                f"{movie['title']} | "
                f"{movie['year']} | "
                f"{movie['language']}"
            )

        try:
            movie_id = int(input("\nEnter the movie ID you watched: "))
        except ValueError:
            print("Please enter a valid movie ID.")
            continue

        selected = matches[matches["movie_id"] == movie_id]

        if selected.empty:
            print("Invalid movie selection.")
            continue

        if movie_id in rated_movie_ids:
            print("You have already rated this movie.")
            continue

        try:
            rating = int(input("Give your rating (1-5): "))
        except ValueError:
            print("Please enter a whole number.")
            continue

        if rating < 1 or rating > 5:
            print("Rating must be between 1 and 5.")
            continue

        movie = selected.iloc[0]

        update_from_rating(
            user_profile,
            movie,
            rating
        )

        # Add the rating to history
        rating_history.append({
            "movie_id": int(movie_id),
            "rating": int(rating)
        })

        rated_movie_ids.append(movie_id)

        # Save updated profile
        save_profile(user_profile)

        # Save rating history
        with open(HISTORY_PATH, "w") as file:
            json.dump(rating_history, file, indent=4)

        print(f"\nRating saved for {movie['title']}!")
        print("Your taste profile has been updated.")

    print("\nFinal user profile:")

    for attribute, value in user_profile.items():
        print(f"{attribute}: {float(value):.3f}")
    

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



# Load saved profile

def main():

    global user_profile
    global rating_history
    global rated_movie_ids

    # Load saved profile
    user_profile = load_profile()

    # Load rating history
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r") as file:
            rating_history = json.load(file)
    else:
        rating_history = []

    # Derive already-rated movie IDs
    rated_movie_ids = [
        record["movie_id"]
        for record in rating_history
    ]

    # Start interactive rating
    rate_movie()


if __name__ == "__main__":
    main()
