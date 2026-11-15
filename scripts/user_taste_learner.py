
import json
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# PATHS AND DATA
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT / "data" / "processed" / "movie_dataset.csv"
HISTORY_PATH = ROOT / "data" / "processed" / "rating_history.json"
PROFILE_PATH = ROOT / "data" / "processed" / "user_profile.json"

df = pd.read_csv(DATASET_PATH)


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

BASE_LEARNING_RATE = 0.20

# Rating strength relative to the base learning rate.
RATING_STRENGTH = {
    1: 1.00,
    2: 0.50,
    3: 0.00,
    4: 0.50,
    5: 1.00
}


# --------------------------------------------------
# PROFILE MANAGEMENT
# --------------------------------------------------

def load_profile():

    if PROFILE_PATH.exists():

        with open(PROFILE_PATH, "r") as file:
            return json.load(file)

    return {
        attribute: 0.50
        for attribute in ATTRIBUTES
    }


def save_profile(user_profile):

    clean_profile = {
        attribute: float(user_profile[attribute])
        for attribute in ATTRIBUTES
    }

    with open(PROFILE_PATH, "w") as file:
        json.dump(clean_profile, file, indent=4)


def load_rating_history():

    if HISTORY_PATH.exists():

        with open(HISTORY_PATH, "r") as file:
            return json.load(file)

    return []


def save_rating_history(rating_history):

    with open(HISTORY_PATH, "w") as file:
        json.dump(rating_history, file, indent=4)


def build_profile_from_history(rating_history):

    # Every rebuild starts from a neutral profile.
    profile = {
        attribute: 0.50
        for attribute in ATTRIBUTES
    }

    # Replay all recorded ratings in chronological order.
    for record in rating_history:

        movie_id = record["movie_id"]
        rating = record["rating"]

        matches = df[df["movie_id"] == movie_id]

        if matches.empty:
            print(f"Warning: Movie ID {movie_id} not found.")
            continue

        movie = matches.iloc[0]

        update_from_rating(
            profile,
            movie,
            rating
        )

    return profile


# --------------------------------------------------
# MOVIE SEARCH
# --------------------------------------------------

def search_movie(title):

    matches = df[
        df["title"].str.contains(
            title,
            case=False,
            na=False
        )
    ]

    return matches


# --------------------------------------------------
# USER PREFERENCE LEARNING
# --------------------------------------------------

def update_preference(
    user_profile,
    movie,
    feedback,
    learning_rate=BASE_LEARNING_RATE
):

    for attribute in ATTRIBUTES:

        old_preference = float(user_profile[attribute])
        movie_value = float(movie[attribute])

        if feedback == "like":

            target = movie_value

        elif feedback == "dislike":

            target = 1 - movie_value

        else:

            raise ValueError(
                "Feedback must be like or dislike"
            )

        new_preference = old_preference + learning_rate * (
            target - old_preference
        )

        user_profile[attribute] = max(
            0.0,
            min(1.0, new_preference)
        )

    return user_profile


def update_from_rating(
    user_profile,
    movie,
    rating,
    learning_rate=BASE_LEARNING_RATE
):

    if rating not in RATING_STRENGTH:
        raise ValueError("Rating must be between 1 and 5.")

    # A 3-star rating does not change the profile.
    if rating == 3:
        return user_profile

    # Strong ratings have a larger learning effect.
    effective_learning_rate = (
        learning_rate * RATING_STRENGTH[rating]
    )

    for attribute in ATTRIBUTES:

        old_value = float(user_profile[attribute])
        movie_value = float(movie[attribute])

        if rating >= 4:

            # Positive feedback: move towards movie attributes.
            target = movie_value

        else:

            # Negative feedback: move away from
            # attributes strongly present in the movie.
            if movie_value <= 0.5:
                continue

            target = 1 - movie_value

        new_value = old_value + effective_learning_rate * (
            target - old_value
        )

        user_profile[attribute] = max(
            0.0,
            min(1.0, new_value)
        )

    return user_profile


# --------------------------------------------------
# INTERACTIVE RATING SYSTEM
# --------------------------------------------------

def rate_movie():

    while True:

        title = input(
            "\nEnter movie name (or 'exit'): "
        ).strip()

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

            movie_id = int(
                input("\nEnter the movie ID you watched: ")
            )

        except ValueError:

            print("Please enter a valid movie ID.")
            continue

        selected = matches[
            matches["movie_id"] == movie_id
        ]

        if selected.empty:
            print("Invalid movie selection.")
            continue

        if movie_id in rated_movie_ids:
            print("You have already rated this movie.")
            continue

        try:

            rating = int(
                input("Give your rating (1-5): ")
            )

        except ValueError:

            print("Please enter a whole number.")
            continue

        if rating not in RATING_STRENGTH:

            print("Rating must be between 1 and 5.")
            continue

        movie = selected.iloc[0]

        # Update the current in-memory profile.
        update_from_rating(
            user_profile,
            movie,
            rating
        )

        # Record the rating.
        rating_history.append({
            "movie_id": int(movie_id),
            "rating": int(rating)
        })

        rated_movie_ids.append(int(movie_id))

        # Persist both files.
        save_profile(user_profile)
        save_rating_history(rating_history)

        print(
            f"\nRating saved for {movie['title']}!"
        )

        print(
            f"Rating strength: "
            f"{RATING_STRENGTH[rating] * 100:.0f}%"
        )

        print("Your taste profile has been updated.")

    print("\nFinal user profile:")

    for attribute, value in user_profile.items():

        print(
            f"{attribute:22}: {float(value):.3f}"
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    global user_profile
    global rating_history
    global rated_movie_ids

    print("Loading movie dataset and rating history...")

    rating_history = load_rating_history()

    # Rebuild the profile from the complete rating history.
    user_profile = build_profile_from_history(
        rating_history
    )

    save_profile(user_profile)

    rated_movie_ids = [
        int(record["movie_id"])
        for record in rating_history
    ]

    print(f"Movies in catalogue: {len(df)}")
    print(f"Recorded ratings: {len(rating_history)}")

    print("\nStarting movie rating system...")

    rate_movie()


if __name__ == "__main__":
    main()
