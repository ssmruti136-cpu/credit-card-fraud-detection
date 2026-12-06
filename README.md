# Credit Card Fraud Detection

Binary classification on `data/creditcard.csv` (284,807 transactions, 31 columns, 0 missing values) using `pandas`, `numpy`, `matplotlib`, and `scikit-learn`.

Only 492 transactions (0.173%) are fraudulent (284,315 non-fraud, 99.827%). Because of this imbalance, models are evaluated on Precision, Recall, F1-score, and PR-AUC (Average Precision) rather than accuracy alone.

## Project Structure

text
Fraud_Detection/
├── data/
│   └── creditcard.csv
├── outputs/
│   ├── class_distribution.png
│   ├── amount_distribution.png
│   ├── pr_curves.png
│   ├── confusion_matrices.png
│   └── models.joblib
├── src/
│   ├── eda.py
│   ├── train.py
│   └── evaluate.py
├── .gitignore
├── README.md
└── requirements.txt


## Setup & Commands

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python src/eda.py
.venv/bin/python src/train.py
.venv/bin/python src/evaluate.py

## Methodology

- Data split: Stratified 80/20 train-test split (`random_state=42`) producing 227,845 training rows (394 frauds) and 56,962 test rows (98 frauds).
- **Preprocessing:** `V1`–`V28` are already PCA-transformed, so each model uses a `Pipeline` with a `ColumnTransformer` that applies `RobustScaler` only to `Time` and `Amount` while passing `V1`–`V28` through unchanged. Fitting the `Pipeline` on `X_train` keeps scaling statistics isolated from the test set.
- **Models compared:**
  - `LogisticRegression(max_iter=1000, random_state=42)`
  - `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`
  - `RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42)`

## Results

### Model Comparison (Test Set)

| Model | Accuracy | Precision | Recall | F1-score | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression (Unweighted) | 0.999157 | 0.828947 | 0.642857 | 0.724138 | 0.738833 |
| LogisticRegression (Balanced) | 0.975492 | 0.060893 | 0.918367 | 0.114213 | 0.717454 |
| RandomForest (Balanced) | 0.999544 | 0.918605 | 0.806122 | 0.858696 | 0.864890 |

LogisticRegression (Balanced) catches the most fraud cases (90/98, recall 0.918) at the cost of 1,388 false positives (0.061 precision). RandomForest (Balanced) achieves the best overall balance (0.859 F1, 0.865 PR-AUC, only 7 false positives).

### Threshold Tuning (RandomForest Balanced)

| Threshold | Precision | Recall | F1-score |
| --- | --- | --- | --- |
| 0.2 | 0.747826 | 0.877551 | 0.807512 |
| 0.3 | 0.838384 | 0.846939 | 0.842640 |
| 0.5 | 0.918605 | 0.806122 | 0.858696 |
| 0.7 | 0.960526 | 0.744898 | 0.839080 |

- 0.5 gives the highest F1-score (0.858696).
- Lowering to 0.2–0.3 catches more fraud (recall up to 0.877551) with more false positives.
- Raising to 0.7 pushes precision to 0.960526 while dropping recall to 0.744898.

## Charts

![Class Distribution](outputs/class_distribution.png)

![Transaction Amount Distribution](outputs/amount_distribution.png)

![Precision-Recall Curves](outputs/pr_curves.png)

![Confusion Matrices](outputs/confusion_matrices.png)
