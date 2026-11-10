
import pandas as pd

# Load both datasets
movies = pd.read_csv("data/raw/movies.csv")
labels = pd.read_csv("data/labels/movie_labels.csv")

# Expected number of records
print("MOVIE DATASET")
print("-----------------------")
print("Total movies:", len(movies))

print("\nLABEL DATASET")
print("-----------------------")
print("Total annotations:", len(labels))

# Check required columns
attributes = [
    "suspense", "complexity", "pacing",
    "emotional_intensity", "humor", "romance",
    "action", "violence", "realism",
    "character_depth", "mystery", "darkness"
]

missing_columns = [
    col for col in attributes if col not in labels.columns
]

print("\nMissing attribute columns:", missing_columns)

# Check whether every movie has a corresponding label
unmatched = set(movies["movie_id"]) - set(labels["movie_id"])

print("Movies without labels:", unmatched)

# Check score ranges
invalid_scores = (
    (labels[attributes] < 0) |
    (labels[attributes] > 1)
).sum().sum()

print("Invalid attribute scores:", invalid_scores)

# Display sample records
print("\nMOVIE SAMPLE")
print(movies[["title", "language"]].head())

print("\nLABEL SAMPLE")
print(labels[["movie_id", "suspense", "complexity", "pacing"]].head())
