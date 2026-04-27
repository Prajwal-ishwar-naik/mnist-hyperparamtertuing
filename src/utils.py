"""
utils.py
────────
Plotting and metric helpers for the MLP project.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def plot_training_history(history):
    """Return a Matplotlib figure with accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
    ax1.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"], label="Train Loss", linewidth=2, color="#e74c3c")
    ax2.plot(history.history["val_loss"], label="Val Loss", linewidth=2, color="#e67e22")
    ax2.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, class_names=None):
    """Return a Matplotlib figure with a confusion-matrix heatmap."""
    if class_names is None:
        class_names = [str(i) for i in range(10)]

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    return fig


def get_classification_report(y_true, y_pred) -> str:
    """Return a formatted classification report string."""
    return classification_report(
        y_true, y_pred, target_names=[f"Digit {i}" for i in range(10)]
    )


def plot_sample_predictions(images, true_labels, pred_labels, n=16):
    """
    Show a grid of sample predictions.

    Parameters
    ----------
    images : ndarray – original 28×28 images
    true_labels, pred_labels : ndarray – integer labels
    n : int – number of samples to show
    """
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))

    for i, ax in enumerate(axes.flat):
        if i >= n or i >= len(images):
            ax.axis("off")
            continue
        ax.imshow(images[i], cmap="gray")
        colour = "green" if true_labels[i] == pred_labels[i] else "red"
        ax.set_title(
            f"True: {true_labels[i]}  Pred: {pred_labels[i]}",
            fontsize=10,
            color=colour,
        )
        ax.axis("off")

    fig.suptitle("Sample Predictions", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_class_distribution(labels, title="Class Distribution"):
    """Bar chart of class frequencies."""
    unique, counts = np.unique(labels, return_counts=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    colours = plt.cm.viridis(np.linspace(0.2, 0.9, len(unique)))
    ax.bar(unique, counts, color=colours, edgecolor="white", linewidth=0.5)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Count")
    ax.set_xticks(unique)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig
