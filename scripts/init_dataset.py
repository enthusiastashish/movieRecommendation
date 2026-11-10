
import os
import pandas as pd

# Project directories
directories = [
    "data/raw",
    "data/processed",
    "data/labels",
    "models",
    "notebooks",
    "evaluation"
]

for directory in directories:
    os.makedirs(directory, exist_ok=True)

# Movie metadata schema
movie_columns = [
    "movie_id",
    "title",
    "year",
    "language",
    "genres",
    "synopsis",
    "metadata_source"
]

# Human annotation schema
label_columns = [
    "movie_id",
    "annotator_id",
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

# Create empty datasets
pd.DataFrame(columns=movie_columns).to_csv(
    "data/raw/movies.csv", index=False
)

pd.DataFrame(columns=label_columns).to_csv(
    "data/labels/movie_labels.csv", index=False
)

print("Dataset structure initialized successfully!")
