"""Analyse detaillee d'un checkpoint EfficientNet sur la validation.

Matrice de confusion, AUC par algorithme stego et par qualite JPEG (75/90/95).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn import metrics
from torch.utils.data import DataLoader

from stego_data import CLASSES, ROOT
from train_efficientnet import DECODERS, IMAGENET_MEAN, IMAGENET_STD, alaska_weighted_auc

# Premier coefficient de la table de quantification luminance -> qualite JPEG.
QUALITY_FROM_Q0 = {8: 75, 3: 90, 2: 95}


def quality_factor(path):
    with Image.open(path) as image:
        return QUALITY_FROM_Q0.get(image.quantization[0][0], -1)


def binary_scores(y_true, score):
    return {"auc": float(metrics.roc_auc_score(y_true, score)),
            "weighted_auc": float(alaska_weighted_auc(y_true, score)),
            "images": int(len(y_true))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "effnet-b0-01" / "best.pt")
    parser.add_argument("--validation-csv", type=Path,
                        default=ROOT / "splits" / "dataset-20k" / "validation" / "images.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = timm.create_model(state["model_name"], pretrained=False, num_classes=len(CLASSES))
    stride = state["config"].get("stem_stride", 2)
    model.conv_stem.stride = (stride, stride)
    if args.batch_size is None:
        args.batch_size = 24 if stride == 2 else 8
    model.load_state_dict(state["model_state_dict"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)

    # Meme decodage que pendant l'entrainement (lu dans la configuration du checkpoint).
    dataset_class = next(cls for cls, description in DECODERS.values()
                         if description == state["config"]["input"])
    dataset = dataset_class(args.validation_csv, ROOT / "data")
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=6, pin_memory=True)
    probs = []
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            images = ((images.cuda(non_blocking=True) - mean) / std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs.append(model(images).float().softmax(1).cpu())
            if i % 100 == 0:
                print(f"  {i * args.batch_size}/{len(dataset)}", flush=True)
    probs = torch.cat(probs).numpy()
    labels = np.array([row[2] for row in dataset.rows])
    qualities = np.array([quality_factor(ROOT / "data" / c / f) for f, c, _ in dataset.rows])
    score = 1.0 - probs[:, 0]
    is_stego = (labels != 0).astype(int)

    report = {"checkpoint": str(args.checkpoint), "epoch": state["epoch"], "classes": list(CLASSES),
              "confusion_rows_true_columns_predicted":
                  metrics.confusion_matrix(labels, probs.argmax(1), labels=range(4)).tolist(),
              "binary_all": binary_scores(is_stego, score),
              "cover_vs_each_method": {}, "by_quality": {}, "mean_stego_score_by_class": {}}
    for k, name in enumerate(CLASSES):
        report["mean_stego_score_by_class"][name] = float(score[labels == k].mean())
        if k:
            mask = (labels == 0) | (labels == k)
            report["cover_vs_each_method"][name] = binary_scores(is_stego[mask], score[mask])
    for q in sorted(set(qualities)):
        mask = qualities == q
        entry = binary_scores(is_stego[mask], score[mask])
        entry["accuracy_4class"] = float((probs[mask].argmax(1) == labels[mask]).mean())
        entry["cover_vs_each_method"] = {
            name: binary_scores(is_stego[mask & ((labels == 0) | (labels == k))],
                                score[mask & ((labels == 0) | (labels == k))])["auc"]
            for k, name in enumerate(CLASSES) if k}
        report["by_quality"][f"QF{q}"] = entry

    # Seuil binaire : meilleur indice de Youden sur la validation (indicatif).
    fpr, tpr, thresholds = metrics.roc_curve(is_stego, score)
    best = int(np.argmax(tpr - fpr))
    report["youden_threshold"] = {"threshold": float(thresholds[best]), "recall_stego": float(tpr[best]),
                                  "recall_cover": float(1 - fpr[best]),
                                  "balanced_accuracy": float((tpr[best] + 1 - fpr[best]) / 2)}
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
