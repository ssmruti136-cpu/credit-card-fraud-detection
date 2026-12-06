from pathlib import Path

import matplotlib

# Non-interactive backend so plots save cleanly without a display server
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
OUTPUT_DIR = ROOT / "outputs"


def save_class_plot(class_counts: pd.Series, out_path: Path) -> None:
    labels = ["Non-Fraud (0)", "Fraud (1)"]
    counts = [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))]
    total = sum(counts)
    pcts = [c / total * 100 for c in counts]
    colors = ["#2b6cb0", "#e53e3e"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars1 = ax1.bar(labels, counts, color=colors, edgecolor="#1a202c", width=0.55)
    ax1.set_title("Class Distribution (Linear)")
    ax1.set_ylabel("Transactions")
    ax1.set_ylim(0, max(counts) * 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, count, pct in zip(bars1, counts, pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,}\n({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # Log scale makes the minority fraud bar readable next to non-fraud
    bars2 = ax2.bar(labels, counts, color=colors, edgecolor="#1a202c", width=0.55)
    ax2.set_yscale("log")
    ax2.set_title("Class Distribution (Log Scale)")
    ax2.set_ylabel("Transactions (log10)")
    ax2.set_ylim(1, max(counts) * 5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, count, pct in zip(bars2, counts, pcts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.25,
            f"{count:,}\n({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_amount_plot(df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Amount is heavily right-skewed (0 to ~25.7k), so plot log1p for readability
    log_amt = np.log1p(df["Amount"].to_numpy())
    ax1.hist(log_amt, bins=50, color="#2b6cb0", edgecolor="#1a202c", alpha=0.85)
    ax1.set_title("Transaction Amount Distribution")
    ax1.set_xlabel("log(1 + Amount)")
    ax1.set_ylabel("Count")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    non_fraud = np.log1p(df.loc[df["Class"] == 0, "Amount"].to_numpy())
    fraud = np.log1p(df.loc[df["Class"] == 1, "Amount"].to_numpy())
    bins = np.linspace(0, max(non_fraud.max(), fraud.max()), 45)

    # Density normalization allows comparing classes despite the 578:1 count ratio
    ax2.hist(non_fraud, bins=bins, density=True, alpha=0.6, color="#2b6cb0", label="Non-Fraud (0)")
    ax2.hist(fraud, bins=bins, density=True, alpha=0.6, color="#e53e3e", label="Fraud (1)")
    ax2.set_title("Normalized Amount by Class")
    ax2.set_xlabel("log(1 + Amount)")
    ax2.set_ylabel("Density")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print(f"Shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")

    class_counts = df["Class"].value_counts().sort_index()
    print("\nClass distribution:")
    for cls, count in class_counts.items():
        pct = count / len(df) * 100
        print(f"  Class {int(cls)}: {int(count):,} ({pct:.6f}%)")

    print("\nAmount summary by class:")
    print(df.groupby("Class")["Amount"].agg(["count", "mean", "median", "min", "max"]).to_string())

    save_class_plot(class_counts, OUTPUT_DIR / "class_distribution.png")
    save_amount_plot(df, OUTPUT_DIR / "amount_distribution.png")
    print(f"\nSaved plots to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
