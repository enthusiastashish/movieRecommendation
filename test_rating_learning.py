
import pandas as pd

from scripts.user_taste_learner import (
    ATTRIBUTES,
    update_from_rating
)

df = pd.read_csv(
    "data/processed/movie_dataset.csv"
)

movie = df[df["movie_id"] == 3].iloc[0]

for rating in [1, 2, 3, 4, 5]:

    profile = {
        attribute: 0.50
        for attribute in ATTRIBUTES
    }

    update_from_rating(
        profile,
        movie,
        rating
    )

    print(
        f"Rating {rating}: "
        f"suspense = {profile['suspense']:.3f}"
    )
