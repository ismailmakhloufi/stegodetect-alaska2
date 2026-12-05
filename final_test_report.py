"""Evaluation finale sur le test interne : metriques, matrices de confusion, courbes ROC.

A lancer UNE SEULE FOIS, apres avoir choisi le modele, la TTA et le seuil sur la validation.
Le seuil binaire (score = 1 - P(Cover)) doit venir de la validation : il n'est pas
re-optimise sur le test.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics

from evaluate_full import predict
from stego_data import CLASSES, ROOT
from train_efficientnet import alaska_weighted_auc

# Palette de reference (skill dataviz) : rampe sequentielle bleue, couleurs categorielles fixes.
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894"]  # JMiPOD, JUNIWARD, UERD
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def plot_confusion(matrix, labels, title, path):
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 2.2, 1.4 * len(labels) + 1.8), dpi=150)
    ax.imshow(normalized, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            dark = normalized[i, j] > 0.55
            ax.text(j, i, f"{matrix[i, j]}\n{normalized[i, j]:.1%}", ha="center", va="center",
                    fontsize=10, color="#ffffff" if dark else TEXT)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Vraie classe")
    ax.set_title(title, fontsize=12, loc="left")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=TEXT_2, length=0)
    # Lignes blanches de 2 px entre les cellules.
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc(curves, title, path):
    """curves : liste (nom, fpr, tpr, auc, couleur)."""
    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9c9c9c", linewidth=1, label="Hasard (AUC 0,50)")
    for name, fpr, tpr, auc, color in curves:
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC {auc:.3f})".replace(".", ","))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Taux de faux positifs (Cover detectees a tort)")
    ax.set_ylabel("Taux de vrais positifs (stego detectees)")
    ax.set_title(title, fontsize=12, loc="left")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_aspect("equal")
    style(ax)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True, help="Seuil choisi sur la validation")
    parser.add_argument("--tta", type=int, choices=(1, 8), default=1)
    parser.add_argument("--csv", type=Path, default=ROOT / "splits" / "dataset-20k" / "test" / "images.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "test")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    probs, labels = predict(args.checkpoint, args.csv, args.tta, None)
    np.save(args.output_dir / "probs.npy", probs)
    predicted = probs.argmax(1)
    is_stego = (labels != 0).astype(int)
    score = 1.0 - probs[:, 0]
    binary_pred = (score >= args.threshold).astype(int)

    cm4 = metrics.confusion_matrix(labels, predicted, labels=range(4))
    cm2 = metrics.confusion_matrix(is_stego, binary_pred, labels=[0, 1])
    report4 = metrics.classification_report(labels, predicted, target_names=CLASSES, output_dict=True,
                                            zero_division=0)
    fpr, tpr, _ = metrics.roc_curve(is_stego, score)
    result = {
        "checkpoint": str(args.checkpoint), "csv": str(args.csv), "tta": args.tta,
        "images": int(len(labels)), "threshold_from_validation": args.threshold,
        "four_class": {
            "accuracy": float(metrics.accuracy_score(labels, predicted)),
            "f1_macro": float(metrics.f1_score(labels, predicted, average="macro")),
            "f1_weighted": float(metrics.f1_score(labels, predicted, average="weighted")),
            "per_class": {name: {k: float(report4[name][k]) for k in ("precision", "recall", "f1-score")}
                          for name in CLASSES},
            "confusion_rows_true_columns_predicted": cm4.tolist(),
        },
        "binary_cover_vs_stego": {
            "auc": float(metrics.roc_auc_score(is_stego, score)),
            "weighted_auc_kaggle": float(alaska_weighted_auc(is_stego, score)),
            "accuracy": float(metrics.accuracy_score(is_stego, binary_pred)),
            "balanced_accuracy": float(metrics.balanced_accuracy_score(is_stego, binary_pred)),
            "precision_stego": float(metrics.precision_score(is_stego, binary_pred, zero_division=0)),
            "recall_stego": float(metrics.recall_score(is_stego, binary_pred)),
            "f1_stego": float(metrics.f1_score(is_stego, binary_pred)),
            "f1_macro": float(metrics.f1_score(is_stego, binary_pred, average="macro")),
            "recall_cover": float(cm2[0, 0] / cm2[0].sum()),
            "confusion_rows_true_columns_predicted": cm2.tolist(),
        },
        "auc_cover_vs_each_method": {},
    }
    curves = []
    for k, name in enumerate(CLASSES[1:], 1):
        mask = (labels == 0) | (labels == k)
        f, t, _ = metrics.roc_curve(is_stego[mask], score[mask])
        auc = float(metrics.roc_auc_score(is_stego[mask], score[mask]))
        result["auc_cover_vs_each_method"][name] = auc
        curves.append((f"Cover vs {name}", f, t, auc, SERIES[k - 1]))

    tag = f"B2, test interne, TTA {args.tta}"
    plot_confusion(cm4, list(CLASSES), f"Matrice de confusion 4 classes ({tag})",
                   args.output_dir / "confusion_4classes.png")
    plot_confusion(cm2, ["Cover", "Stego"], f"Matrice de confusion binaire, seuil {args.threshold:.3f}",
                   args.output_dir / "confusion_binaire.png")
    plot_roc([("Cover vs Stego", fpr, tpr, result["binary_cover_vs_stego"]["auc"], SERIES[0])],
             f"Courbe ROC binaire ({tag})", args.output_dir / "roc_binaire.png")
    plot_roc(curves, f"Courbes ROC par algorithme ({tag})", args.output_dir / "roc_par_algorithme.png")
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output_dir / "classification_report.txt").write_text(
        metrics.classification_report(labels, predicted, target_names=CLASSES, digits=4), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
