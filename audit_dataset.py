"""Audit ALASKA#2 images without modifying the original dataset."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    raise SystemExit(
        "Pillow est requis. Installez-le avec : "
        "python -m pip install -r requirements.txt"
    )


CLASSES = ("Cover", "JMiPOD", "JUNIWARD", "UERD")
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}


def audit(data_dir: Path, max_images: int | None) -> dict:
    folders = {name: data_dir / name for name in CLASSES}
    missing = [str(path) for path in folders.values() if not path.is_dir()]
    if missing:
        raise ValueError("Dossiers introuvables : " + ", ".join(missing))

    files = {
        name: {p.name: p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        for name, folder in folders.items()
    }
    all_names = set().union(*(set(entries) for entries in files.values()))
    common_names = set.intersection(*(set(entries) for entries in files.values()))
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir.resolve()),
        "max_images_per_class": max_images,
        "grouping": {
            "unique_filenames": len(all_names),
            "complete_groups": len(common_names),
            "incomplete_groups": len(all_names - common_names),
            "missing_by_class": {
                name: {"count": len(all_names - set(entries)),
                       "examples": sorted(all_names - set(entries))[:20]}
                for name, entries in files.items()
            },
            "note": "Matching filenames are treated as candidate source groups; provenance is not independently verified.",
        },
        "classes": {},
    }

    for name, entries in files.items():
        names = sorted(entries)
        selected = names[:max_images] if max_images is not None else names
        sizes, modes, formats = Counter(), Counter(), Counter()
        failures = []
        print(f"{name} : vérification de {len(selected)} / {len(names)} images", flush=True)
        for index, filename in enumerate(selected, 1):
            try:
                with Image.open(entries[filename]) as image:
                    image.load()  # Decode pixels to detect more errors than a header-only check.
                    sizes[f"{image.width}x{image.height}"] += 1
                    modes[image.mode] += 1
                    formats[image.format or "unknown"] += 1
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                failures.append({"filename": filename, "error": str(exc)})
            if index % 10000 == 0:
                print(f"  {index} / {len(selected)}", flush=True)
        report["classes"][name] = {
            "image_files": len(names),
            "inspected": len(selected),
            "failed": len(failures),
            "failures": failures,
            "dimensions": dict(sizes.most_common()),
            "modes": dict(modes.most_common()),
            "formats": dict(formats.most_common()),
        }
    return report


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("la valeur doit être supérieure à zéro")
    return number


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Vérifie les images ALASKA#2 sans les modifier.")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "reports" / "audit.json")
    parser.add_argument("--max-images", type=positive_int, default=None,
                        help="Limite par classe pour un test rapide (premiers noms triés).")
    args = parser.parse_args()
    try:
        report = audit(args.data_dir, args.max_images)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Rapport enregistré : {args.output}")
    print(f"Groupes complets : {report['grouping']['complete_groups']} ; "
          f"incomplets : {report['grouping']['incomplete_groups']}")
    for name, result in report["classes"].items():
        print(f"{name} : {result['failed']} erreur(s) sur {result['inspected']} image(s) vérifiée(s)")


if __name__ == "__main__":
    main()
