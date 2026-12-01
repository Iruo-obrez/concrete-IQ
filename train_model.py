"""
train_model.py
==============
Trains the machine learning model that powers CONCRETE IQ.

Run it once before starting the app (and again whenever you want to retrain):

    python train_model.py

What this script does, step by step:
    1. Loads the UCI Concrete Compressive Strength dataset from data/.
    2. Cleans it: checks the columns, removes rows with missing or invalid
       values, and removes exact duplicate rows.
    3. Splits it into 80% training data and 20% testing data.
    4. Trains a Random Forest Regressor on the training data only.
    5. Evaluates the model on the unseen test data (R², MAE, RMSE).
    6. Saves the trained model (with Joblib) and the evaluation results
       (as JSON) in model/, so the app can load them instantly instead of
       retraining every time it starts.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

# ---------------------------------------------------------------------------
# Settings (shared with app.py and database.py, so they are defined only once)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

CSV_PATH = DATA_DIR / "concrete_data.csv"     # clean CSV (shipped with the project)
XLS_PATH = DATA_DIR / "Concrete_Data.xls"     # original UCI file (optional fallback)
MODEL_PATH = MODEL_DIR / "concrete_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

DATASET_PAGE = "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength"

# The eight input variables (features), in the same order as the UCI file.
FEATURES = [
    "cement",               # kg/m³
    "blast_furnace_slag",   # kg/m³
    "fly_ash",              # kg/m³
    "water",                # kg/m³
    "superplasticizer",     # kg/m³
    "coarse_aggregate",     # kg/m³
    "fine_aggregate",       # kg/m³
    "age",                  # days
]
TARGET = "strength"         # compressive strength in MPa (what we predict)

TEST_SIZE = 0.20            # 20% of the data is held back for testing
RANDOM_STATE = 42           # fixed seed so results are the same every run
N_TREES = 200               # number of decision trees in the forest


# ---------------------------------------------------------------------------
# Step 1: Load the dataset
# ---------------------------------------------------------------------------
def print_setup_instructions():
    """Explain how to get the dataset. We never invent fake training data."""
    print(
        "\n[ERROR] Dataset not found.\n\n"
        "This project uses the UCI Concrete Compressive Strength dataset.\n"
        "To set it up:\n"
        f"  1. Open {DATASET_PAGE}\n"
        "  2. Click 'Download' and unzip the file.\n"
        f"  3. Copy 'Concrete_Data.xls' into: {DATA_DIR}\n"
        "  4. Run:  pip install xlrd   (needed to read .xls files)\n"
        "  5. Run:  python train_model.py\n"
    )


def load_dataset() -> pd.DataFrame:
    """Load the dataset from the CSV, or from the original UCI .xls file."""
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)

    elif XLS_PATH.exists():
        try:
            df = pd.read_excel(XLS_PATH)
        except ImportError:
            print("[ERROR] Reading .xls files needs the 'xlrd' package. Run: pip install xlrd")
            sys.exit(1)
        # The UCI file has long column names; rename them (same order) to short ones.
        df.columns = FEATURES + [TARGET]
        df.to_csv(CSV_PATH, index=False)  # save a clean CSV for next time
        print(f"Converted {XLS_PATH.name} -> {CSV_PATH.name}")

    else:
        print_setup_instructions()
        sys.exit(1)

    # Make sure every column we need is actually there.
    missing_columns = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_columns:
        print(f"[ERROR] The dataset is missing these columns: {missing_columns}")
        sys.exit(1)

    return df[FEATURES + [TARGET]]


# ---------------------------------------------------------------------------
# Step 2: Clean the dataset
# ---------------------------------------------------------------------------
def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove invalid rows and duplicates. Returns the clean data and a report."""
    rows_raw = len(df)

    # Turn anything that is not a number into NaN ("not a number")...
    df = df.apply(pd.to_numeric, errors="coerce")
    # ...then drop rows with missing values or physically impossible negatives.
    df = df.dropna()
    df = df[(df >= 0).all(axis=1)]
    rows_after_invalid = len(df)

    # Duplicate rows could end up in BOTH the training and test sets, which
    # would make the test score look better than it really is.
    df = df.drop_duplicates().reset_index(drop=True)

    report = {
        "rows_raw": rows_raw,
        "invalid_removed": rows_raw - rows_after_invalid,
        "duplicates_removed": rows_after_invalid - len(df),
        "rows_used": len(df),
    }
    return df, report


# ---------------------------------------------------------------------------
# Step 5 helper: evaluation metrics
# ---------------------------------------------------------------------------
def evaluate(model, X, y) -> dict:
    """Compare the model's predictions with the real lab results."""
    predictions = model.predict(X)
    return {
        "r2": round(float(r2_score(y, predictions)), 4),
        "mae": round(float(mean_absolute_error(y, predictions)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y, predictions))), 4),
    }


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print(" CONCRETE IQ - model training")
    print("=" * 60)

    # 1 + 2. Load and clean
    df, report = clean_dataset(load_dataset())
    print(f"Rows loaded: {report['rows_raw']}")
    print(f"Invalid rows removed: {report['invalid_removed']}")
    print(f"Duplicate rows removed: {report['duplicates_removed']}")
    print(f"Rows used for modelling: {report['rows_used']}")

    X = df[FEATURES]   # inputs
    y = df[TARGET]     # output we want to predict

    # 3. Train/test split (80/20). The test set is never shown to the model
    #    during training, so it tells us how well the model handles NEW mixes.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

    # 4. Train the Random Forest
    model = RandomForestRegressor(n_estimators=N_TREES, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)

    # 5. Evaluate on the test set (the honest score) and the training set
    #    (to check for overfitting: a huge gap would be a warning sign).
    test_metrics = evaluate(model, X_test, y_test)
    train_metrics = evaluate(model, X_train, y_train)

    # 5-fold cross-validation on the training data: train/test 5 times on
    # different slices to check the score is not just a lucky split.
    cv_scores = cross_val_score(
        RandomForestRegressor(n_estimators=N_TREES, random_state=RANDOM_STATE, n_jobs=-1),
        X_train, y_train, cv=5, scoring="r2",
    )

    # A simple baseline for comparison: ordinary Linear Regression.
    baseline = LinearRegression().fit(X_train, y_train)
    baseline_metrics = evaluate(baseline, X_test, y_test)

    print("\nTest-set performance (Random Forest):")
    print(f"  R²   = {test_metrics['r2']:.4f}")
    print(f"  MAE  = {test_metrics['mae']:.2f} MPa")
    print(f"  RMSE = {test_metrics['rmse']:.2f} MPa")
    print(f"  Training R² = {train_metrics['r2']:.4f}")
    print(f"  5-fold CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"Baseline Linear Regression test R² = {baseline_metrics['r2']:.4f}")

    # Which inputs did the forest rely on most? (values add up to 1.0)
    importance = sorted(
        zip(FEATURES, model.feature_importances_), key=lambda pair: pair[1], reverse=True
    )

    # 6. Save the model and everything the app needs to display
    MODEL_DIR.mkdir(exist_ok=True)
    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    joblib.dump(
        {"model": model, "features": FEATURES, "sklearn_version": sklearn.__version__},
        MODEL_PATH,
        compress=3,  # compress the file so it stays small
    )

    test_predictions = model.predict(X_test)
    test_set = X_test.copy()
    test_set["actual"] = y_test.round(2)
    test_set["predicted"] = np.round(test_predictions, 2)

    metrics = {
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
        "model": {
            "type": "RandomForestRegressor",
            "n_estimators": N_TREES,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        },
        "dataset": {
            "source": "UCI Machine Learning Repository - Concrete Compressive Strength (Yeh, 1998)",
            "url": DATASET_PAGE,
            **report,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            # Min/max of each input, used by the app to warn about unusual values.
            "feature_ranges": {
                f: {"min": float(df[f].min()), "max": float(df[f].max()), "mean": round(float(df[f].mean()), 2)}
                for f in FEATURES
            },
            # All observed strengths, used to explain where a prediction sits.
            "strength_values": sorted(df[TARGET].round(2).tolist()),
        },
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
        "cross_validation": {
            "folds": 5,
            "r2_mean": round(float(cv_scores.mean()), 4),
            "r2_std": round(float(cv_scores.std()), 4),
        },
        "baseline_linear_regression": baseline_metrics,
        "feature_importance": {f: round(float(v), 4) for f, v in importance},
        "test_set": test_set.to_dict(orient="records"),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model   -> {MODEL_PATH.relative_to(BASE_DIR)}")
    print(f"Saved metrics -> {METRICS_PATH.relative_to(BASE_DIR)}")
    print("Done. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
