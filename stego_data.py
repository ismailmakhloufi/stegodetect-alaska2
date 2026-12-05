"""Dataset PyTorch pour les listes CSV ALASKA2 (une ligne = fichier, classe, label)."""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


CLASSES = ("Cover", "JMiPOD", "JUNIWARD", "UERD")
ROOT = Path(__file__).resolve().parent


class StegoDataset(Dataset):
    def __init__(self, csv_path, data_dir):
        self.data_dir = Path(data_dir)
        with Path(csv_path).open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"filename", "class_name", "label"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Colonnes manquantes dans {csv_path}")
            self.rows = []
            for line, row in enumerate(reader, 2):
                name, class_name = row["filename"], row["class_name"]
                try:
                    label = int(row["label"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Label invalide a la ligne {line} de {csv_path}") from exc
                if (class_name not in CLASSES or label != CLASSES.index(class_name)
                        or not name or Path(name).name != name or name in {".", ".."}):
                    raise ValueError(f"Entree invalide a la ligne {line} de {csv_path}")
                self.rows.append((name, class_name, label))
        if not self.rows:
            raise ValueError(f"Aucune image dans {csv_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        filename, class_name, label = self.rows[index]
        path = self.data_dir / class_name / filename
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            pixels = bytearray(image.tobytes())
        tensor = torch.frombuffer(pixels, dtype=torch.uint8)
        tensor = tensor.reshape(height, width, 3).permute(2, 0, 1).to(torch.float32).div_(255.0)
        return tensor, label

