"""Select source-name groups from ALASKA and create new 70/15/15 manifests."""

import argparse
import csv
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CLASSES = ("Cover", "JMiPOD", "JUNIWARD", "UERD")
EXTENSIONS = {".jpg", ".jpeg"}


def main():
    parser = argparse.ArgumentParser(description="Selectionne 20 000 groupes puis cree un nouveau decoupage.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "splits" / "dataset-20k")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    groups_by_class = {}
    for name in CLASSES:
        folder = args.data_dir / name
        if not folder.is_dir():
            parser.error(f"Dossier absent : {folder}")
        groups_by_class[name] = {p.name for p in folder.iterdir()
                                 if p.is_file() and p.suffix.lower() in EXTENSIONS}
    reference = groups_by_class[CLASSES[0]]
    if len(reference) < 20000 or any(names != reference for names in groups_by_class.values()):
        parser.error("Classes incompletes ou moins de 20 000 groupes disponibles")
    names = random.Random(args.seed).sample(sorted(reference), 20000)
    partitions = {"train": names[:14000], "validation": names[14000:17000], "test": names[17000:]}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for partition, filenames in partitions.items():
        output = args.output_dir / partition
        output.mkdir()
        with (output / "images.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("filename", "class_name", "label"))
            for filename in filenames:
                for label, class_name in enumerate(CLASSES):
                    writer.writerow((filename, class_name, label))
        print(f"{partition} : {len(filenames)} groupes, {len(filenames) * 4} images")
    metadata = {"source": str(args.data_dir.resolve()), "seed": args.seed,
                "selected_groups": 20000, "groups": {key: len(value) for key, value in partitions.items()},
                "classes": list(CLASSES), "sampling": "random sample from all original filename groups",
                "note": "Matching filenames are assumed to share a source; originals are not deleted."}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Listes creees : {args.output_dir}")
    print("Aucun JPEG ni ancien resultat n'a ete supprime ou modifie.")


if __name__ == "__main__":
    main()
