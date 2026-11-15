import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "indian_movies_corrected.csv"
MODEL_PATH = ROOT / "models" / "movie_taste" / "movie_taste_model.joblib"
OUTPUT_PATH = ROOT / "data" / "processed" / "predicted_movies.csv"

ATTRIBUTES = [
    "suspense", "complexity", "pacing", "emotional_intensity",
    "humor", "romance", "action", "violence", "realism",
    "character_depth", "mystery", "darkness",
]
FEATURES = ["synopsis", "genres", "language", "year"]


def ask_required(prompt):
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("This field is required.")


def ask_year():
    while True:
        value = input("Release year: ").strip()
        try:
            year = int(value)
            if 1888 <= year <= 2100:
                return year
        except ValueError:
            pass
        print("Enter a valid four-digit year.")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place indian_movies_corrected.csv in data/raw/."
        )
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Run train_movie_taste_model.py first."
        )

    catalogue = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    print("\nAdd a movie that is NOT already in the 360-movie dataset.")
    print("The model will estimate its 12 taste attributes from its metadata.\n")

    title = ask_required("Movie title: ")
    year = ask_year()
    language = ask_required("Language (e.g. Hindi, Tamil, Malayalam): ")
    genres = ask_required("Genres separated by semicolons (e.g. Crime; Thriller): ")
    synopsis = ask_required("Synopsis: ")

    duplicate = catalogue[
        (catalogue["title"].str.casefold() == title.casefold())
        & (catalogue["year"].astype(int) == year)
        & (catalogue["language"].str.casefold() == language.casefold())
    ]
    if not duplicate.empty:
        print("\nThis movie already exists in the reviewed catalogue.")
        print("I will not replace its reviewed attribute scores with predictions.")
        print(duplicate[["movie_id", "title", "year", "language"]].to_string(index=False))
        return

    features = pd.DataFrame([{
        "synopsis": synopsis,
        "genres": genres,
        "language": language,
        "year": year,
    }], columns=FEATURES)

    prediction = model.predict(features)[0]
    prediction = [float(max(0.0, min(1.0, value))) for value in prediction]

    next_id = int(catalogue["movie_id"].max()) + 1
    record = {
        "movie_id": next_id,
        "title": title,
        "year": year,
        "language": language,
        "genres": genres,
        "synopsis": synopsis,
        "metadata_source": "user_supplied_metadata; attributes=model_predicted",
    }
    record.update(dict(zip(ATTRIBUTES, prediction)))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        existing = pd.read_csv(OUTPUT_PATH)
        same_movie = (
            (existing["title"].str.casefold() == title.casefold())
            & (existing["year"].astype(int) == year)
            & (existing["language"].str.casefold() == language.casefold())
        )
        if same_movie.any():
            print("\nThis movie already exists in predicted_movies.csv.")
            print("No duplicate row was added.")
            return
        result = pd.concat([existing, pd.DataFrame([record])], ignore_index=True)
    else:
        result = pd.DataFrame([record])

    result.to_csv(OUTPUT_PATH, index=False)

    print("\nPredicted taste attributes (0 = low, 1 = high):\n")
    for attribute, value in zip(ATTRIBUTES, prediction):
        print(f"{attribute:22s}: {value:.3f}")

    print(f"\nSaved as movie_id {next_id} to:")
    print(OUTPUT_PATH)
    print("\nThese are model estimates, not human-reviewed labels.")
    print("The original 360 reviewed movie scores were not changed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(1)