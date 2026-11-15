Movie Taste Model — first training run

Files:
- train_movie_taste_model.py: reproducible training and comparison script.
- movie_taste_model.joblib: Random Forest pipeline fitted on all 360 supplied movies.
- model_comparison.csv: 5-fold cross-validation comparison.
- attribute_metrics.csv: out-of-fold MAE and R² per attribute and model.
- model_metadata.json: model details and limitations.

Run inside the project:
1. Put indian_movies_corrected.csv at data/raw/indian_movies_corrected.csv.
2. Install dependencies:
   python -m pip install pandas numpy scikit-learn joblib
3. Run:
   python train_movie_taste_model.py

Optional explicit paths:
   python train_movie_taste_model.py --data data/raw/indian_movies_corrected.csv --output-dir models/movie_taste

First run, five-fold shuffled cross-validation:
- RandomForest: mean MAE 0.0708, mean R² 0.6490
- ExtraTrees: mean MAE 0.0716, mean R² 0.6344
- Ridge: mean MAE 0.0742, mean R² 0.6394
- Mean-prediction baseline MAE: 0.1601

RandomForest was selected by mean cross-validation MAE. The saved pipeline is refitted on all 360 rows.

Limitations:
The targets are human-reviewed, AI-assisted annotations, not objective ground truth. These metrics measure reproduction of those labels, not human-level understanding or user satisfaction. The dataset is small and language-imbalanced. Treat this as an experimental model, not a validated production system.
