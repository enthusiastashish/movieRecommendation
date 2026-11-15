from pathlib import Path
import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ATTRIBUTES = [
    "suspense", "complexity", "pacing", "emotional_intensity",
    "humor", "romance", "action", "violence", "realism",
    "character_depth", "mystery", "darkness",
]
FEATURES = ["synopsis", "genres", "language", "year"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and compare models for the 12 movie-taste attributes."
    )
    parser.add_argument(
        "--data", default="data/raw/indian_movies_corrected.csv",
        help="Path to indian_movies_corrected.csv",
    )
    parser.add_argument(
        "--output-dir", default="models/movie_taste",
        help="Directory for the trained model and evaluation reports.",
    )
    return parser.parse_args()


def load_and_validate(path):
    df = pd.read_csv(path)
    required = ["movie_id", *FEATURES, *ATTRIBUTES]
    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if df["movie_id"].duplicated().any():
        duplicates = df.loc[df["movie_id"].duplicated(), "movie_id"].tolist()
        raise ValueError(f"Duplicate movie_id values: {duplicates[:10]}")
    if df[ATTRIBUTES].isna().any().any():
        missing = df[ATTRIBUTES].isna().sum()
        raise ValueError(f"Missing target labels:\n{missing[missing > 0]}")
    if not df[ATTRIBUTES].apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("All 12 attribute scores must be between 0 and 1.")
    if df[FEATURES].isna().any().any():
        print("Warning: some input features are missing; imputers will handle them.")
    df["synopsis"] = df["synopsis"].fillna("")
    df["genres"] = df["genres"].fillna("")
    df["language"] = df["language"].fillna("Unknown")
    return df


def make_preprocessor():
    # Each text field gets its own vocabulary. Preprocessing is fitted inside
    # each CV fold, preventing vocabulary leakage from validation folds.
    return ColumnTransformer(
        transformers=[
            ("synopsis", TfidfVectorizer(
                max_features=5000, ngram_range=(1, 2), min_df=2,
                sublinear_tf=True
            ), "synopsis"),
            ("genres", TfidfVectorizer(
                token_pattern=r"(?u)\b\w+\b", lowercase=True
            ), "genres"),
            ("language", OneHotEncoder(handle_unknown="ignore"), ["language"]),
            ("year", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), ["year"]),
        ],
        remainder="drop",
    )


def make_pipeline(regressor):
    return Pipeline([
        ("features", make_preprocessor()),
        ("model", regressor),
    ])


def main():
    args = parse_args()
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate(data_path)
    X = df[FEATURES].copy()
    y = df[ATTRIBUTES].copy()

    print(f"Loaded {len(df)} movies.")
    print(f"Training features: {', '.join(FEATURES)}")
    print(f"Prediction targets: {len(ATTRIBUTES)} attributes.")
    print("Evaluation: 5-fold shuffled cross-validation.")

    models = {
        "Ridge": Ridge(alpha=2.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2,
            max_features=0.8, random_state=42, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2,
            max_features=0.8, random_state=42, n_jobs=-1
        ),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    summary_rows = []
    attribute_rows = []
    fitted_results = {}

    for name, regressor in models.items():
        print(f"\nEvaluating {name}...")
        pipeline = make_pipeline(regressor)
        scores = cross_validate(
            pipeline, X, y, cv=cv, scoring=scoring,
            return_estimator=True, n_jobs=1, error_score="raise"
        )
        fold_mae = -scores["test_mae"]
        fold_r2 = scores["test_r2"]
        summary_rows.append({
            "model": name,
            "mean_mae": float(np.mean(fold_mae)),
            "std_mae": float(np.std(fold_mae)),
            "mean_r2": float(np.mean(fold_r2)),
            "std_r2": float(np.std(fold_r2)),
        })

        # Collect out-of-fold predictions so each row is evaluated only by
        # a model that did not train on that row.
        oof_predictions = np.zeros((len(df), len(ATTRIBUTES)), dtype=float)
        for (train_idx, valid_idx), estimator in zip(cv.split(X, y), scores["estimator"]):
            oof_predictions[valid_idx] = estimator.predict(X.iloc[valid_idx])

        for index, attribute in enumerate(ATTRIBUTES):
            attribute_rows.append({
                "model": name,
                "attribute": attribute,
                "oof_mae": float(mean_absolute_error(y.iloc[:, index], oof_predictions[:, index])),
                "oof_r2": float(r2_score(y.iloc[:, index], oof_predictions[:, index])),
            })
        fitted_results[name] = (pipeline, oof_predictions)

    # A mean-prediction baseline shows whether the models beat a simple
    # strategy that ignores synopsis, genre, language and year.
    baseline_predictions = np.zeros_like(y.to_numpy(dtype=float))
    for train_idx, valid_idx in cv.split(X, y):
        train_mean = y.iloc[train_idx, :].mean().to_numpy()
        baseline_predictions[valid_idx] = train_mean
    baseline_mae = mean_absolute_error(y, baseline_predictions)
    baseline_r2 = r2_score(y, baseline_predictions, multioutput="uniform_average")

    summary = pd.DataFrame(summary_rows).sort_values("mean_mae")
    summary.to_csv(output_dir / "model_comparison.csv", index=False)
    attribute_report = pd.DataFrame(attribute_rows)
    attribute_report.to_csv(output_dir / "attribute_metrics.csv", index=False)

    best_name = summary.iloc[0]["model"]
    best_pipeline = make_pipeline(models[best_name])
    best_pipeline.fit(X, y)
    joblib.dump(best_pipeline, output_dir / "movie_taste_model.joblib")

    metadata = {
        "model": best_name,
        "features": FEATURES,
        "attributes": ATTRIBUTES,
        "training_rows": int(len(df)),
        "evaluation": "5-fold shuffled cross-validation; out-of-fold predictions",
        "random_state": 42,
        "warning": (
            "Targets are human-reviewed, AI-assisted annotations, not objective ground truth. "
            "The saved model is fitted on all supplied rows; CV metrics estimate generalisation."
        ),
    }
    with open(output_dir / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\n=== MODEL COMPARISON (lower MAE is better) ===")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nMean baseline MAE: {baseline_mae:.4f}")
    print(f"Mean baseline R2:  {baseline_r2:.4f}")
    print(f"\nBest model by mean CV MAE: {best_name}")
    print(f"Saved model: {output_dir / 'movie_taste_model.joblib'}")
    print(f"Saved reports: {output_dir / 'model_comparison.csv'}, {output_dir / 'attribute_metrics.csv'}")
    print("\nNote: CV scores are estimates, not proof of human-level understanding.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
