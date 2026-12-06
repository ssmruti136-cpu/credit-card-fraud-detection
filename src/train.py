from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
OUTPUT_DIR = ROOT / "outputs"

SCALED_COLS = ["Time", "Amount"]
V_COLS = [f"V{i}" for i in range(1, 29)]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {X_train.shape} (fraud={int(y_train.sum())}) | Test: {X_test.shape} (fraud={int(y_test.sum())})")

    models = {
        "LogisticRegression (Unweighted)": LogisticRegression(max_iter=1000, random_state=42),
        "LogisticRegression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForest (Balanced)": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42
        ),
    }

    trained_pipelines = {}
    rows = []

    for name, clf in models.items():
        print(f"Training {name}...")
        # V1-V28 are already PCA-scaled; only Time and Amount need scaling (RobustScaler handles outliers).
        # Keeping ColumnTransformer inside Pipeline ensures scaler stats are fit only on X_train.
        preprocessor = ColumnTransformer(
            transformers=[
                ("scale", RobustScaler(), SCALED_COLS),
                ("passthrough", "passthrough", V_COLS),
            ],
            remainder="drop",
        )
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-score": f1_score(y_test, y_pred, zero_division=0),
                "PR-AUC": average_precision_score(y_test, y_prob),
            }
        )

    results = pd.DataFrame(rows).set_index("Model")
    print("\nTest Set Comparison:")
    print(results.to_string(float_format=lambda v: f"{v:.6f}"))

    out_path = OUTPUT_DIR / "models.joblib"
    joblib.dump(trained_pipelines, out_path)
    print(f"\nSaved models to {out_path}")


if __name__ == "__main__":
    main()
