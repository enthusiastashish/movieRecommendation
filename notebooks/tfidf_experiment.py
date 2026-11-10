
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "processed" / "movie_dataset.csv"
)

# Convert synopsis text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=100
)

X = vectorizer.fit_transform(df["synopsis"].fillna(""))

# Inspect the resulting matrix
print("Matrix shape:", X.shape)

# Display vocabulary
print("\nVocabulary:")
print(vectorizer.get_feature_names_out())

# Inspect one movie
movie_index = 1

feature_names = vectorizer.get_feature_names_out()
scores = X[movie_index].toarray()[0]

top_words = sorted(
    zip(feature_names, scores),
    key=lambda x: x[1],
    reverse=True
)

print("\nTop TF-IDF words for:")
print(df.iloc[movie_index]["title"])

for word, score in top_words[:10]:
    print(f"{word}: {score:.4f}")


#new set

from sklearn.metrics.pairwise import cosine_similarity

# Calculate similarity between every pair of movies
similarity_matrix = cosine_similarity(X)

# Select Drishyam
movie_index = 1

# Get similarity scores against all movies
similarities = similarity_matrix[movie_index]

# Sort movies by similarity, excluding itself
similar_movies = similarities.argsort()[::-1][1:6]

print("\nMovies most similar to Drishyam:\n")

for idx in similar_movies:
    print(
        df.iloc[idx]["title"],
        "->",
        round(similarities[idx], 3)
    )



# new set 2


# Compare movies using their 12 cinematic attributes

attributes = [
    "suspense", "complexity", "pacing",
    "emotional_intensity", "humor", "romance",
    "action", "violence", "realism",
    "character_depth", "mystery", "darkness"
]

# Create a numerical matrix from movie attributes
Y = df[attributes].fillna(0)

# Calculate attribute similarity
attribute_similarity = cosine_similarity(Y)

# Select Drishyam
movie_index = 1

similarities = attribute_similarity[movie_index]

# Exclude Drishyam itself
similar_movies = similarities.argsort()[::-1][1:6]

print("\nMovies with similar cinematic attributes to Drishyam:\n")

for idx in similar_movies:
    print(
        df.iloc[idx]["title"],
        "->",
        round(similarities[idx], 3)
    )
