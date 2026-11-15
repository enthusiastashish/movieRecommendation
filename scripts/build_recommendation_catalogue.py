from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REVIEWED_PATH = ROOT / "data" / "raw" / "indian_movies_corrected.csv"
PREDICTED_PATH = ROOT / "data" / "processed" / "predicted_movies.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "recommendation_catalogue.csv"

ATTRIBUTES = [
    "suspense", "complexity", "pacing", "emotional_intensity",
    "humor", "romance", "action", "violence", "realism",
    "character_depth", "mystery", "darkness",
]
REQUIRED_COLUMNS = [
    "movie_id", "title", "year", "language", "genres", "synopsis",
    "metadata_source", *ATTRIBUTES,
]


def main():
    for path in (REVIEWED_PATH, PREDICTED_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    reviewed = pd.read_csv(REVIEWED_PATH)
    predicted = pd.read_csv(PREDICTED_PATH)

    for name, frame in (("reviewed", reviewed), ("predicted", predicted)):
        missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
        if missing:
            raise ValueError(f"{name} CSV is missing columns: {missing}")
        if frame["movie_id"].isna().any():
            raise ValueError(f"{name} CSV contains missing movie IDs.")
        if frame["movie_id"].duplicated().any():
            raise ValueError(f"{name} CSV contains duplicate movie IDs.")
        if frame[ATTRIBUTES].isna().any().any():
            raise ValueError(f"{name} CSV contains missing taste scores.")
        if not frame[ATTRIBUTES].apply(lambda col: col.between(0, 1).all()).all():
            raise ValueError(f"{name} CSV has taste scores outside 0–1.")

    collisions = set(reviewed["movie_id"]) & set(predicted["movie_id"])
    if collisions:
        raise ValueError(
            "Movie ID collision between reviewed and predicted catalogues: "
            f"{sorted(collisions)}. Resolve IDs before merging."
        )

    # Keep the reviewed rows first. Their scores are never replaced.
    catalogue = pd.concat(
        [reviewed[REQUIRED_COLUMNS], predicted[REQUIRED_COLUMNS]],
        ignore_index=True,
    )
    catalogue["annotation_type"] = [
        "human_reviewed_ai_assisted"
    ] * len(reviewed) + ["model_predicted"] * len(predicted)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    catalogue.to_csv(OUTPUT_PATH, index=False)

    print(f"Reviewed movies: {len(reviewed)}")
    print(f"Predicted movies: {len(predicted)}")
    print(f"Combined catalogue: {len(catalogue)}")
    print(f"Saved to: {OUTPUT_PATH}")
    print("\nAnnotation counts:")
    print(catalogue["annotation_type"].value_counts().to_string())
    print("\nOriginal reviewed CSV was not modified.")


if __name__ == "__main__":
    main()
