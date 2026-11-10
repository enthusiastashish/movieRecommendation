
import pandas as pd
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent

MOVIES_PATH = ROOT / "data" / "raw" / "movies.csv"
LABELS_PATH = ROOT / "data" / "labels" / "movie_labels.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "movie_dataset.csv"

# Load datasets
movies = pd.read_csv(MOVIES_PATH)
labels = pd.read_csv(LABELS_PATH)

# Define target attributes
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

# Basic checks
assert "movie_id" in movies.columns
assert "movie_id" in labels.columns

assert not movies["movie_id"].duplicated().any(), \
    "Duplicate movie IDs found in movies.csv"

assert not labels["movie_id"].duplicated().any(), \
    "Duplicate movie IDs found in movie_labels.csv"

assert all(col in labels.columns for col in attributes), \
    "One or more target attributes are missing"

# Merge metadata and labels
dataset = movies.merge(
    labels[["movie_id"] + attributes],
    on="movie_id",
    how="inner",
    validate="one_to_one"
)

# Check merge
assert len(dataset) == len(movies) == len(labels), \
    "Some records were lost during merging"

# Check attribute ranges
for col in attributes:
    invalid = dataset[col].dropna().between(0, 1).all()
    assert invalid, f"Invalid values found in {col}"

# Save processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
dataset.to_csv(OUTPUT_PATH, index=False)

print("Dataset preparation successful!")
print(f"Movies: {len(dataset)}")
print(f"Features: {len(movies.columns) - 1}")
print(f"Target attributes: {len(attributes)}")
print(f"Saved to: {OUTPUT_PATH}")
print("\nDataset preview:")
print(dataset[["movie_id", "title"] + attributes[:3]].head())
