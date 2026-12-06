from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
OUTPUT_DIR = ROOT / "outputs"
MODELS_PATH = OUTPUT_DIR / "models.joblib"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Match the exact split used in train.py
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    models = joblib.load(MODELS_PATH)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#2b6cb0", "#dd6b20", "#2f855a"]
    for (name, pipe), color in zip(models.items(), colors):
        y_prob = pipe.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.step(recall, precision, where="post", label=f"{name} (AP = {ap:.4f})", color=color, linewidth=2)

    prevalence = float(y_test.mean())
    ax.axhline(prevalence, color="#718096", linestyle="--", linewidth=1.2, label=f"Baseline ({prevalence:.4f})")
    ax.set_title("Precision-Recall Curves (Test Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pr_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(models), figsize=(16, 4.8))
    for ax, (name, pipe) in zip(axes, models.items()):
        y_pred = pipe.predict(X_test)
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=["Non-Fraud (0)", "Fraud (1)"],
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format=",d",
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    rf_prob = models["RandomForest (Balanced)"].predict_proba(X_test)[:, 1]
    tuning_rows = []
    for t in [0.2, 0.3, 0.5, 0.7]:
        y_pred_t = (rf_prob >= t).astype(int)
        tuning_rows.append(
            {
                "Threshold": f"{t:.1f}",
                "Precision": precision_score(y_test, y_pred_t, zero_division=0),
                "Recall": recall_score(y_test, y_pred_t, zero_division=0),
                "F1-score": f1_score(y_test, y_pred_t, zero_division=0),
            }
        )

    print("Threshold Tuning - RandomForest (Balanced):")
    print(pd.DataFrame(tuning_rows).set_index("Threshold").to_string(float_format=lambda v: f"{v:.6f}"))


if __name__ == "__main__":
    main()
