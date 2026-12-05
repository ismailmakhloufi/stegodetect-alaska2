"""Compare toutes les combinaisons de modeles a partir des probabilites sauvegardees.

Usage : python combine_probs.py --csv <images.csv> fichier1-probs.npy fichier2-probs.npy ...
Les fichiers doivent provenir du meme CSV (meme ordre d'images), via evaluate_full.py.
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from sklearn import metrics

from train_efficientnet import alaska_weighted_auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("probs", type=Path, nargs="+")
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as handle:
        labels = np.array([int(row["label"]) for row in csv.DictReader(handle)])
    probs = {p.stem.replace("-probs", "").split("-", 2)[-1]: np.load(p) for p in args.probs}
    is_stego = (labels != 0).astype(int)
    rows = []
    for size in range(1, len(probs) + 1):
        for names in itertools.combinations(probs, size):
            p = np.mean([probs[n] for n in names], axis=0)
            score = 1 - p[:, 0]
            fpr, tpr, _ = metrics.roc_curve(is_stego, score)
            juni = (labels == 0) | (labels == 2)
            rows.append((alaska_weighted_auc(is_stego, score), metrics.roc_auc_score(is_stego, score),
                         (p.argmax(1) == labels).mean(), float(np.max((tpr + 1 - fpr) / 2)),
                         metrics.roc_auc_score(is_stego[juni], score[juni]), " + ".join(names)))
    print(f"{'AUC pond.':>9} {'AUC':>6} {'Acc4':>6} {'AccEq':>6} {'JUNI':>6}  modeles")
    for row in sorted(rows, reverse=True):
        print(f"{row[0]:9.4f} {row[1]:6.4f} {row[2]:6.4f} {row[3]:6.4f} {row[4]:6.4f}  {row[5]}")


if __name__ == "__main__":
    main()
