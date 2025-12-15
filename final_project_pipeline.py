from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_CSV = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_CSV = DATA_DIR / "UNSW_NB15_testing-set.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


TARGET_CLASSES = {"Normal", "Fuzzers"}
FEATURE_START = "spkts"
FEATURE_END = "is_sm_ips_ports"
RANDOM_STATE = 42


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    return train_df, test_df


def filter_binary(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["attack_cat"].isin(TARGET_CLASSES)].copy()


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    cols = df.columns
    start_idx = cols.get_loc(FEATURE_START)
    end_idx = cols.get_loc(FEATURE_END)
    return cols[start_idx : end_idx + 1].tolist()


def prepare_split(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = train_df[features].values
    y_train = (train_df["attack_cat"] == "Fuzzers").astype(int).values
    x_test = test_df[features].values
    y_test = (test_df["attack_cat"] == "Fuzzers").astype(int).values
    return x_train, y_train, x_test, y_test


def combine_and_split(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    combined = pd.concat([train_df, test_df], ignore_index=True)
    x = combined[features].values
    y = (combined["attack_cat"] == "Fuzzers").astype(int).values
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    return x_train, y_train, x_test, y_test


def build_models() -> Dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=400, n_jobs=-1, class_weight="balanced"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "LinearSVM": LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(
    model, x_train, y_train, x_test, y_test, model_name: str, split_name: str
) -> Dict[str, object]:
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", model),
        ]
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    # Probabilities or decision scores for ROC-AUC
    if hasattr(pipeline, "predict_proba"):
        y_score = pipeline.predict_proba(x_test)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        y_score = pipeline.decision_function(x_test)
    else:
        # Fallback to predicted labels; note: ROC/PR will be degenerate
        y_score = y_pred

    metrics = {
        "split": split_name,
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
    }
    return metrics, pipeline, y_pred, y_score


def save_confusion_matrix(y_true, y_pred, title: str, filename: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Fuzzers"])
    ax.set_yticklabels(["Normal", "Fuzzers"])

    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, f"{val}", ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / filename, dpi=200)
    plt.close(fig)


def save_roc_curves(
    curves: List[Tuple[str, np.ndarray, np.ndarray]], split_name: str, filename: str
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    for label, fpr, tpr in curves:
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves ({split_name})")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / filename, dpi=200)
    plt.close(fig)


def save_pr_curves(
    curves: List[Tuple[str, np.ndarray, np.ndarray]], split_name: str, filename: str
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    for label, precision, recall in curves:
        ax.plot(recall, precision, label=label)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall ({split_name})")
    ax.legend(loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / filename, dpi=200)
    plt.close(fig)


def main():
    train_df, test_df = load_data()
    train_df = filter_binary(train_df)
    test_df = filter_binary(test_df)

    features = get_feature_columns(train_df)

    # Provided split
    x_train_p, y_train_p, x_test_p, y_test_p = prepare_split(train_df, test_df, features)

    # Combined random split
    x_train_r, y_train_r, x_test_r, y_test_r = combine_and_split(train_df, test_df, features)

    models = build_models()
    all_metrics: List[Dict[str, object]] = []

    # Storage for ROC/PR curves on both splits
    roc_curves_provided: List[Tuple[str, np.ndarray, np.ndarray]] = []
    pr_curves_provided: List[Tuple[str, np.ndarray, np.ndarray]] = []
    roc_curves_random: List[Tuple[str, np.ndarray, np.ndarray]] = []
    pr_curves_random: List[Tuple[str, np.ndarray, np.ndarray]] = []

    best_provided = {"model": None, "score": -np.inf, "pred": None, "true": None}
    best_random = {"model": None, "score": -np.inf, "pred": None, "true": None}

    for name, model in models.items():
        metrics_p, pipe_p, y_pred_p, y_score_p = evaluate_model(
            model, x_train_p, y_train_p, x_test_p, y_test_p, name, "provided"
        )
        all_metrics.append(metrics_p)

        fpr, tpr, _ = roc_curve(y_test_p, y_score_p)
        prec, rec, _ = precision_recall_curve(y_test_p, y_score_p)
        roc_curves_provided.append((name, fpr, tpr))
        pr_curves_provided.append((name, prec, rec))

        if metrics_p["roc_auc"] > best_provided["score"]:
            best_provided = {
                "model": name,
                "score": metrics_p["roc_auc"],
                "pred": y_pred_p,
                "true": y_test_p,
            }

        metrics_r, _, y_pred_r, y_score_r = evaluate_model(
            model, x_train_r, y_train_r, x_test_r, y_test_r, name, "random"
        )
        all_metrics.append(metrics_r)

        fpr_r, tpr_r, _ = roc_curve(y_test_r, y_score_r)
        prec_r, rec_r, _ = precision_recall_curve(y_test_r, y_score_r)
        roc_curves_random.append((name, fpr_r, tpr_r))
        pr_curves_random.append((name, prec_r, rec_r))

        if metrics_r["roc_auc"] > best_random["score"]:
            best_random = {
                "model": name,
                "score": metrics_r["roc_auc"],
                "pred": y_pred_r,
                "true": y_test_r,
            }

    # Save metrics table
    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = ARTIFACTS_DIR / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Save plots for provided split
    save_roc_curves(roc_curves_provided, "provided", "roc_provided.png")
    save_pr_curves(pr_curves_provided, "provided", "pr_provided.png")

    # Save plots for random split
    save_roc_curves(roc_curves_random, "random", "roc_random.png")
    save_pr_curves(pr_curves_random, "random", "pr_random.png")

    # Confusion matrices for best models
    if best_provided["true"] is not None and best_provided["pred"] is not None:
        cm_title = f"Confusion Matrix (provided, {best_provided['model']})"
        save_confusion_matrix(
            best_provided["true"],
            best_provided["pred"],
            cm_title,
            "confusion_provided.png",
        )

    if best_random["true"] is not None and best_random["pred"] is not None:
        cm_title = f"Confusion Matrix (random, {best_random['model']})"
        save_confusion_matrix(
            best_random["true"],
            best_random["pred"],
            cm_title,
            "confusion_random.png",
        )

    # Basic dataset stats
    stats = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_class_counts": train_df["attack_cat"].value_counts().to_dict(),
        "test_class_counts": test_df["attack_cat"].value_counts().to_dict(),
        "features_used": features,
    }
    with open(ARTIFACTS_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved metrics to {metrics_path}")
    print(f"Artifacts directory: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
