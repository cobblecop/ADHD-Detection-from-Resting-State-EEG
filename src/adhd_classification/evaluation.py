"""Evaluation helpers for the binary ADHD classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_proba: Sequence[float] | None = None,
) -> dict[str, float]:
    """Return accuracy, ROC-AUC and the ADHD-class precision/recall."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )
    adhd = report.get("1", {})
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_adhd": float(adhd.get("precision", 0.0)),
        "recall_adhd": float(adhd.get("recall", 0.0)),
        "f1_adhd": float(adhd.get("f1-score", 0.0)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    class_names: Sequence[str] = ("Healthy", "ADHD"),
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
):
    """Plot a labelled confusion matrix and optionally save it."""
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax


def plot_roc_curve(
    y_true: Sequence[int],
    y_proba: Sequence[float],
    *,
    title: str = "ROC Curve",
    save_path: str | Path | None = None,
):
    """Plot a ROC curve with its AUC and optionally save it."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="tab:blue", label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--")
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=title,
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax


def plot_feature_importance(
    importances: Sequence[float],
    feature_names: Sequence[str],
    *,
    top_n: int = 20,
    title: str = "Feature importance",
    save_path: str | Path | None = None,
):
    """Plot the top ``top_n`` feature importances."""
    order = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(6, max(3, 0.25 * len(order))))
    ax.barh(np.asarray(feature_names)[order], np.asarray(importances)[order])
    ax.set(xlabel="Importance", title=title)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax
