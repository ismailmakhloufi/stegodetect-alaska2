"""Etend l'entrainement de dataset-20k a 40 000 groupes sans toucher validation ni test.

Les 26 000 groupes ajoutes sont tires parmi ceux qui n'apparaissent dans aucun
fichier de dataset-20k (train, validation, test). Aucun JPEG n'est copie ni modifie.
"""

import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = ("Cover", "JMiPOD", "JUNIWARD", "UERD")


def groups(csv_path):
    with csv_path.open(encoding="utf-8", newline="") as handle:
        return {row["filename"] for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=ROOT / "splits" / "dataset-20k")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "splits" / "train-40k")
    parser.add_argument("--total-groups", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train = groups(args.base / "train" / "images.csv")
    used = train | groups(args.base / "validation" / "images.csv") | groups(args.base / "test" / "images.csv")
    available = None
    for name in CLASSES:
        names = {p.name for p in (ROOT / "data" / name).iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}}
        available = names if available is None else available & names
    candidates = sorted(available - used)
    extra = args.total_groups - len(train)
    if extra < 0 or extra > len(candidates):
        parser.error(f"{len(candidates)} groupes disponibles, {extra} demandes")
    added = random.Random(args.seed).sample(candidates, extra)
    selected = sorted(train) + sorted(added)
    random.Random(args.seed).shuffle(selected)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "images.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("filename", "class_name", "label"))
        for filename in selected:
            for label, class_name in enumerate(CLASSES):
                writer.writerow((filename, class_name, label))
    metadata = {"base": str(args.base), "seed": args.seed, "groups": len(selected),
                "from_base_train": len(train), "added_unused_groups": extra,
                "validation_and_test": "unchanged, from base; no overlap with this file"}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{len(selected)} groupes ({len(train)} existants + {extra} nouveaux), {len(selected) * 4} images")


if __name__ == "__main__":
    main()
