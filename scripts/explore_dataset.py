
import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
movies = pd.read_csv("data/raw/movies.csv")
labels = pd.read_csv("data/labels/movie_labels.csv")

attributes = [
    "suspense", "complexity", "pacing",
    "emotional_intensity", "humor", "romance",
    "action", "violence", "realism",
    "character_depth", "mystery", "darkness"
]

# 1. Movies by language
print("\nMOVIES BY LANGUAGE")
print(movies["language"].value_counts())

# 2. Statistical summary of attributes
print("\nATTRIBUTE STATISTICS")
print(labels[attributes].describe().round(2))

# 3. Missing values
print("\nMISSING VALUES")
print(labels[attributes].isnull().sum())

# 4. Duplicate movie IDs
print("\nDUPLICATE LABEL RECORDS")
print(labels["movie_id"].duplicated().sum())

# 5. Attribute distribution
labels[attributes].hist(
    figsize=(15, 10),
    bins=10,
    edgecolor="black"
)

plt.suptitle("Distribution of Movie Taste Attributes")
plt.tight_layout()
plt.show()
