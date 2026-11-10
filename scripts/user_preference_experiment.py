
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)

attributes = [
    "suspense", "complexity", "pacing",
    "emotional_intensity", "humor", "romance",
    "action", "violence", "realism",
    "character_depth", "mystery", "darkness"
]

# Example user preference profile
user_preferences = [
    0.95,  # suspense
    0.90,  # complexity
    0.85,  # pacing
    0.50,  # emotional intensity
    0.10,  # humor
    0.00,  # romance
    0.40,  # action
    0.30,  # violence
    0.70,  # realism
    0.70,  # character depth
    0.95,  # mystery
    0.60   # darkness
]

# Convert movie attributes into a matrix
movie_vectors = df[attributes].fillna(0)

# Convert user preferences into a 2D vector
user_vector = [user_preferences]

# Calculate similarity
scores = cosine_similarity(
    user_vector,
    movie_vectors
)[0]

# Add scores to the dataset
df["recommendation_score"] = scores

# Rank movies
ranked_movies = df.sort_values(
    by="recommendation_score",
    ascending=False
)

print("\nTop 10 recommendations:\n")

for _, movie in ranked_movies.head(10).iterrows():
    print(
        f"{movie['title']} ({movie['year']}) "
        f"-> {movie['recommendation_score']:.3f}"
    )
