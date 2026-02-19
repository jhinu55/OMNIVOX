"""
verify_universality.py
=======================
Explainable AI (XAI) Audit using Random Forest Feature Importance.

Loads physics_features_output.csv (44 acoustic features per chunk),
trains a RandomForest to classify Native vs Non-Native, and extracts
the Top 10 most predictive features with a publication-quality bar chart.

Usage:
    python verify_universality.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend for server
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    # ── 1. Data Loading ──
    CSV_PATH = "physics_features_output.csv"
    logger.info("Loading %s ...", CSV_PATH)
    df = pd.read_csv(CSV_PATH)
    logger.info("Loaded %d rows × %d columns", *df.shape)

    # Drop dp_id — not a predictive feature
    df = df.drop(columns=["dp_id"])

    # ── 2. Preprocessing ──
    X = df.drop(columns=["nativity_status"])
    y_raw = df["nativity_status"]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)  # Native=0, Non-Native=1 (or vice versa)
    logger.info(
        "Classes: %s  |  X shape: %s  |  y distribution: %s",
        dict(zip(le.classes_, np.bincount(y))),
        X.shape,
        dict(zip(le.classes_, np.bincount(y))),
    )

    # ── 3. Model Training ──
    logger.info("Training RandomForestClassifier (n_estimators=100) ...")
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X, y)

    # Quick cross-validation score for context
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    logger.info(
        "5-Fold CV Accuracy: %.2f%% ± %.2f%%",
        cv_scores.mean() * 100, cv_scores.std() * 100,
    )

    # ── 4. Feature Importance Extraction ──
    importances = clf.feature_importances_
    feature_names = X.columns.tolist()

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    # ── 5. Terminal Output — Top 10 ──
    top10 = importance_df.head(10)

    print("\n" + "=" * 65)
    print("  XAI AUDIT: TOP 10 PREDICTIVE FEATURES (Random Forest)")
    print("=" * 65)
    print(f"  {'Rank':<6} {'Feature':<25} {'Importance':>12}")
    print("  " + "-" * 45)
    for i, row in top10.iterrows():
        print(f"  {i+1:<6} {row['feature']:<25} {row['importance']:>12.4f}")
    print("=" * 65)
    print(f"  5-Fold CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print("=" * 65 + "\n")

    # Save full importance table
    importance_df.to_csv("Feature_Importance_Full.csv", index=False)
    logger.info("Saved → Feature_Importance_Full.csv")

    # ── 6. Visualization — Horizontal Bar Chart ──
    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, ax = plt.subplots(figsize=(10, 6))

    palette = sns.color_palette("viridis", n_colors=10)

    # Plot in ascending order so highest importance is at the top
    top10_sorted = top10.sort_values("importance", ascending=True)

    bars = ax.barh(
        top10_sorted["feature"],
        top10_sorted["importance"],
        color=palette,
        edgecolor="white",
        linewidth=0.8,
    )

    # Add value labels on bars
    for bar, val in zip(bars, top10_sorted["importance"]):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#333333",
        )

    ax.set_xlabel("Feature Importance (Gini)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Acoustic Signature Audit:\nTop Predictive Features for Arabic Fluency",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    # Subtitle with accuracy
    ax.text(
        0.98, 0.02,
        f"RF 5-Fold CV Accuracy: {cv_scores.mean()*100:.1f}%",
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=9, fontstyle="italic", color="#666666",
    )

    plt.tight_layout()
    plt.savefig("Feature_Importance_Audit.png", dpi=300, bbox_inches="tight")
    logger.info("Saved → Feature_Importance_Audit.png")
    plt.close()

    print("Done. Files saved:")
    print("  • Feature_Importance_Full.csv")
    print("  • Feature_Importance_Audit.png")


if __name__ == "__main__":
    main()
