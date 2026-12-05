"""Evaluation complete d'un ou plusieurs checkpoints EfficientNet.

Calcule toutes les variantes de metriques (precision 4 classes, precision binaire
equilibree et non equilibree, AUC classique et ponderee), avec option de moyenne
sur 8 orientations (TTA) et de combinaison de plusieurs modeles.

Le seuil binaire doit etre choisi sur la validation puis reutilise sur le test :
  1) --csv validation  -> affiche le seuil optimal
  2) --csv test --threshold <seuil de l'etape 1>
Le test interne ne doit etre evalue qu'une fois le modele choisi.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn import metrics
from torch.utils.data import DataLoader

from stego_data import CLASSES, ROOT
from train_efficientnet import DECODERS, IMAGENET_MEAN, IMAGENET_STD, alaska_weighted_auc


def orientations(images, count):
    """Les 8 transformations du carre (4 rotations x retournement), ou 1."""
    for k in range(4 if count == 8 else 1):
        rotated = torch.rot90(images, k, dims=(2, 3))
        yield rotated
        if count == 8:
            yield torch.flip(rotated, dims=(3,))


def predict(checkpoint, csv_path, tta, batch_size):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = timm.create_model(state["model_name"], pretrained=False, num_classes=len(CLASSES))
    stride = state["config"].get("stem_stride", 2)
    model.conv_stem.stride = (stride, stride)
    model.load_state_dict(state["model_state_dict"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    dataset_class = next(cls for cls, description in DECODERS.values()
                         if description == state["config"]["input"])
    dataset = dataset_class(csv_path, ROOT / "data")
    batch_size = batch_size or (24 if stride == 2 else 8)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=6, pin_memory=True)
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    probs = []
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            images = (images.cuda(non_blocking=True) - mean) / std
            total = 0
            for view in orientations(images, tta):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    total = total + model(view.contiguous(memory_format=torch.channels_last)).float().softmax(1)
            probs.append((total / tta).cpu())
            if i % 100 == 0:
                print(f"  {Path(checkpoint).parent.name} : {i * batch_size}/{len(dataset)}", flush=True)
    labels = np.array([row[2] for row in dataset.rows])
    return torch.cat(probs).numpy(), labels


def binary_accuracy(is_stego, score, threshold):
    pred = score >= threshold
    recall_stego = float(pred[is_stego == 1].mean())
    recall_cover = float((~pred)[is_stego == 0].mean())
    return {"threshold": float(threshold), "accuracy_unbalanced_1cover_3stego": float((pred == is_stego).mean()),
            "balanced_accuracy": (recall_stego + recall_cover) / 2,
            "recall_stego": recall_stego, "recall_cover": recall_cover}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True,
                        help="Un ou plusieurs best.pt ; plusieurs = moyenne des probabilites")
    parser.add_argument("--csv", type=Path, default=ROOT / "splits" / "dataset-20k" / "validation" / "images.csv")
    parser.add_argument("--tta", type=int, choices=(1, 8), default=1)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Seuil binaire fixe (choisi sur la validation). Sinon : seuil optimal ici.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    all_probs, labels = [], None
    for checkpoint in args.checkpoints:
        probs, labels = predict(checkpoint, args.csv, args.tta, args.batch_size)
        all_probs.append(probs)
        np.save(args.output.with_name(f"{args.output.stem}-{checkpoint.parent.name}-probs.npy"), probs)
    probs = np.mean(all_probs, axis=0)
    is_stego = (labels != 0).astype(int)
    score = 1.0 - probs[:, 0]

    fpr, tpr, thresholds = metrics.roc_curve(is_stego, score)
    best = int(np.argmax(tpr - fpr))
    report = {
        "checkpoints": [str(c) for c in args.checkpoints], "csv": str(args.csv), "tta": args.tta,
        "images": int(len(labels)),
        "accuracy_4class": float((probs.argmax(1) == labels).mean()),
        "per_class_recall_4class": {name: float((probs.argmax(1)[labels == k] == k).mean())
                                    for k, name in enumerate(CLASSES)},
        "confusion_rows_true_columns_predicted":
            metrics.confusion_matrix(labels, probs.argmax(1), labels=range(4)).tolist(),
        "auc": float(metrics.roc_auc_score(is_stego, score)),
        "weighted_auc_kaggle": float(alaska_weighted_auc(is_stego, score)),
        "cover_vs_each_method_auc": {
            name: float(metrics.roc_auc_score(is_stego[(labels == 0) | (labels == k)],
                                              score[(labels == 0) | (labels == k)]))
            for k, name in enumerate(CLASSES) if k},
        "binary_threshold_0.5": binary_accuracy(is_stego, score, 0.5),
        "binary_threshold_optimal_here": binary_accuracy(is_stego, score, thresholds[best]),
    }
    if args.threshold is not None:
        report["binary_threshold_fixed"] = binary_accuracy(is_stego, score, args.threshold)
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
