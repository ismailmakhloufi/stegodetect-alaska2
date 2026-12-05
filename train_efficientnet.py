"""EfficientNet pre-entraine (ImageNet) pour ALASKA2 : 4 classes, reprise possible.

Score binaire = 1 - P(Cover). Metrique principale : AUC ponderee ALASKA2.
"""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn import metrics
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from jpeg_decode import decode_rgb_unrounded
from stego_data import CLASSES, ROOT, StegoDataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DctDataset(StegoDataset):
    """Meme liste d'images, mais decodage DCT sans arrondi (voir jpeg_decode.py)."""

    def __getitem__(self, index):
        filename, class_name, label = self.rows[index]
        return torch.from_numpy(decode_rgb_unrounded(self.data_dir / class_name / filename)), label


DECODERS = {"pillow": (StegoDataset, "RGB 512x512, ImageNet normalization"),
            "dct": (DctDataset, "RGB 512x512 float from DCT coefficients without rounding, ImageNet normalization")}


class Augmented(Dataset):
    """Rotation 90 degres et retournement aleatoires : ne detruisent pas le signal stego."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        # Index entier : augmentation tiree au hasard. Tuple (index, k, flip) : augmentation imposee,
        # utilisee en mode paires pour appliquer la meme transformation aux 4 versions d'une image.
        if isinstance(index, tuple):
            index, k, flip = index
        else:
            k, flip = int(torch.randint(4, (1,))), torch.rand(1).item() < 0.5
        image, label = self.base[index]
        if k:
            image = torch.rot90(image, k, dims=(1, 2))
        if flip:
            image = torch.flip(image, dims=(2,))
        return image.contiguous(), label


def pair_batches(groups, groups_per_batch, generator):
    """Lots de plusieurs groupes complets (Cover + 3 stego de la meme image).

    Meme rotation/retournement pour les 4 versions d'un groupe ; positions melangees dans le lot.
    """
    order = torch.randperm(len(groups), generator=generator).tolist()
    batches = []
    for start in range(0, len(order) - groups_per_batch + 1, groups_per_batch):
        items = []
        for g in order[start:start + groups_per_batch]:
            k = int(torch.randint(4, (1,), generator=generator))
            flip = bool(torch.randint(2, (1,), generator=generator))
            items.extend((index, k, flip) for index in groups[g])
        permutation = torch.randperm(len(items), generator=generator).tolist()
        batches.append([items[i] for i in permutation])
    return batches


def alaska_weighted_auc(y_true, y_score):
    """Metrique officielle de la competition ALASKA2 (TPR [0,0.4] poids 2, [0.4,1] poids 1)."""
    tpr_thresholds, weights = [0.0, 0.4, 1.0], [2, 1]
    fpr, tpr, _ = metrics.roc_curve(y_true, y_score, pos_label=1)
    areas = np.array(tpr_thresholds[1:]) - np.array(tpr_thresholds[:-1])
    normalization = np.dot(areas, weights)
    total = 0.0
    for i, weight in enumerate(weights):
        y_min, y_max = tpr_thresholds[i], tpr_thresholds[i + 1]
        mask = (y_min < tpr) & (tpr < y_max)
        if not mask.any():
            continue
        x_padding = np.linspace(fpr[mask][-1], 1, 100)
        x = np.concatenate([fpr[mask], x_padding])
        y = np.concatenate([tpr[mask], [y_max] * len(x_padding)]) - y_min
        total += metrics.auc(x, y) * weight
    return total / normalization


@torch.no_grad()
def evaluate(model, loader, normalize):
    model.eval()
    losses, probs, labels_all = 0.0, [], []
    for images, labels in loader:
        images = normalize(images.cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
        labels = labels.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
        logits = logits.float()
        losses += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        probs.append(logits.softmax(1).cpu())
        labels_all.append(labels.cpu())
    probs, labels_all = torch.cat(probs).numpy(), torch.cat(labels_all).numpy()
    predictions = probs.argmax(1)
    binary_true = (labels_all != 0).astype(int)
    binary_score = 1.0 - probs[:, 0]
    binary_pred = (binary_score >= 0.5).astype(int)
    recall_stego = (binary_pred[binary_true == 1] == 1).mean()
    recall_cover = (binary_pred[binary_true == 0] == 0).mean()
    return {
        "loss": losses / len(labels_all),
        "accuracy_4class": float((predictions == labels_all).mean()),
        "weighted_auc": float(alaska_weighted_auc(binary_true, binary_score)),
        "auc": float(metrics.roc_auc_score(binary_true, binary_score)),
        "binary_balanced_accuracy": float((recall_stego + recall_cover) / 2),
        "binary_recall_stego": float(recall_stego),
        "binary_recall_cover": float(recall_cover),
        "images": int(len(labels_all)),
    }


def atomic_save(data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="EfficientNet pre-entraine pour ALASKA2 (CUDA, reprise).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--stem-stride", type=int, choices=(1, 2), default=2,
                        help="1 : premiere couche sans reduction (pleine resolution, ~4x plus lent)")
    parser.add_argument("--batching", choices=("random", "pairs"), default="random",
                        help="pairs : chaque lot contient les 4 versions de batch-size/4 images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--decoder", choices=sorted(DECODERS), default="pillow",
                        help="pillow : pixels arrondis (experience 0) ; dct : sans arrondi")
    parser.add_argument("--train-csv", type=Path, default=ROOT / "splits" / "dataset-20k" / "train" / "images.csv")
    parser.add_argument("--validation-csv", type=Path,
                        default=ROOT / "splits" / "dataset-20k" / "validation" / "images.csv")
    parser.add_argument("--save-every", type=int, default=500, help="Mises a jour entre deux checkpoints.")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Test technique : arret apres ce nombre de mises a jour.")
    parser.add_argument("--max-validation-images", type=int, default=None,
                        help="Test technique : validation partielle (non representative).")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.save_every) < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, save-every et learning-rate doivent etre positifs")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponible : aucun entrainement sur CPU.")

    train_csv, validation_csv = args.train_csv.resolve(), args.validation_csv.resolve()
    config = {
        "model": args.model, "pretrained": "ImageNet (timm)", "num_classes": len(CLASSES),
        **({"stem_stride": 1} if args.stem_stride == 1 else {}),
        "optimizer": "AdamW", "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "schedule": f"linear warmup {args.warmup_steps} steps then cosine to 0",
        "batch_size": args.batch_size, "epochs": args.epochs, "seed": args.seed,
        "precision": "bfloat16 autocast", "input": DECODERS[args.decoder][1],
        "augmentation": "random rot90 + horizontal flip", "batching": ("random images (groups mixed)" if args.batching == "random" else
                     "pairs: batch-size/4 complete groups per batch, same augmentation within a group, "
                     "positions shuffled"),
        "train_csv": str(train_csv), "train_csv_sha256": sha256(train_csv),
        "validation_csv": str(validation_csv), "validation_csv_sha256": sha256(validation_csv),
        "selection": "best validation weighted AUC",
    }
    run_dir = args.output_dir.resolve()
    checkpoint_path = run_dir / "last.pt"

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dataset_class = DECODERS[args.decoder][0]
    train_base = dataset_class(train_csv, ROOT / "data")
    validation = dataset_class(validation_csv, ROOT / "data")
    if {r[0] for r in train_base.rows} & {r[0] for r in validation.rows}:
        raise ValueError("Fuite de donnees : noms presents dans train et validation")
    train_data = Augmented(train_base)
    groups = {}
    for index, (filename, _, label) in enumerate(train_base.rows):
        groups.setdefault(filename, {})[label] = index
    groups = [[members[label] for label in range(len(CLASSES))]
              for _, members in sorted(groups.items()) if sorted(members) == list(range(len(CLASSES)))]
    if args.batching == "pairs":
        if args.batch_size % len(CLASSES):
            parser.error("En mode pairs, batch-size doit etre un multiple de 4")
        if len(groups) * len(CLASSES) != len(train_base):
            raise ValueError("Groupes d'entrainement incomplets : mode pairs impossible")
    if args.max_validation_images:
        validation = Subset(validation, range(min(args.max_validation_images, len(validation))))

    steps_per_epoch = (len(train_data) // args.batch_size if args.batching == "random"
                       else len(groups) // (args.batch_size // len(CLASSES)))
    total_steps = steps_per_epoch * args.epochs

    model = timm.create_model(args.model, pretrained=not args.resume, num_classes=len(CLASSES))
    model.conv_stem.stride = (args.stem_stride, args.stem_stride)
    model = model.cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)

    def normalize(x):
        return (x - mean) / std

    epoch, step_in_epoch, steps, best_score = 1, 0, 0, -1.0
    total_loss, total_correct, total_images = 0.0, 0, 0
    if args.resume:
        if not checkpoint_path.is_file():
            raise SystemExit(f"Checkpoint introuvable : {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise SystemExit("La configuration differe du checkpoint : reprendre avec les memes options.")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        epoch, step_in_epoch, steps, best_score = (state[k] for k in ("epoch", "step_in_epoch", "steps", "best_score"))
        total_loss, total_correct, total_images = (state[k] for k in ("total_loss", "total_correct", "total_images"))
        print(f"Reprise : epoque {epoch}, lot {step_in_epoch}/{steps_per_epoch}, {steps} mises a jour", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def save():
        atomic_save({"config": config, "epoch": epoch, "step_in_epoch": step_in_epoch, "steps": steps,
                     "best_score": best_score, "total_loss": total_loss, "total_correct": total_correct,
                     "total_images": total_images, "model_state_dict": model.state_dict(),
                     "optimizer_state_dict": optimizer.state_dict(),
                     "scheduler_state_dict": scheduler.state_dict()}, checkpoint_path)

    loader_options = {"num_workers": args.num_workers, "pin_memory": True,
                      "persistent_workers": False, "prefetch_factor": 4 if args.num_workers else None}
    print(f"GPU : {torch.cuda.get_device_name(0)} ; modele : {args.model} ; resultats : {run_dir}", flush=True)
    print(f"{len(train_data)} images d'entrainement, {steps_per_epoch} lots par epoque", flush=True)
    if args.max_steps or args.max_validation_images:
        print("ATTENTION : test limite, pas une evaluation du modele.", flush=True)

    steps_this_run = 0
    try:
        while epoch <= args.epochs:
            # Ordre deterministe par epoque : permet de reprendre au bon lot.
            generator = torch.Generator().manual_seed(args.seed * 1000 + epoch)
            if args.batching == "pairs":
                batches = pair_batches(groups, args.batch_size // len(CLASSES), generator)
                loader = DataLoader(train_data, batch_sampler=batches[step_in_epoch:steps_per_epoch],
                                    **loader_options)
            else:
                order = torch.randperm(len(train_data), generator=generator).tolist()
                order = order[step_in_epoch * args.batch_size: steps_per_epoch * args.batch_size]
                loader = DataLoader(Subset(train_data, order), batch_size=args.batch_size, shuffle=False,
                                    drop_last=True, **loader_options)
            model.train()
            print(f"Epoque {epoch}/{args.epochs} - lot {step_in_epoch}/{steps_per_epoch}", flush=True)
            start = time.time()
            for images, labels in loader:
                images = normalize(images.cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
                labels = labels.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(images)
                loss = nn.functional.cross_entropy(logits.float(), labels)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Perte non finie ; le dernier checkpoint reste disponible.")
                loss.backward()
                optimizer.step()
                scheduler.step()
                count = len(labels)
                total_loss += loss.item() * count
                total_correct += (logits.argmax(1) == labels).sum().item()
                total_images += count
                step_in_epoch += 1
                steps += 1
                steps_this_run += 1
                if steps % 100 == 0:
                    speed = steps_this_run / (time.time() - start)
                    eta = (steps_per_epoch - step_in_epoch) / max(speed, 1e-9) / 60
                    print(f"  lot {step_in_epoch}/{steps_per_epoch} ; perte={total_loss/total_images:.4f} ; "
                          f"acc={total_correct/total_images:.4f} ; lr={scheduler.get_last_lr()[0]:.2e} ; "
                          f"{speed:.2f} lots/s ; fin d'epoque ~{eta:.0f} min", flush=True)
                if steps % args.save_every == 0:
                    save()
                if args.max_steps is not None and steps_this_run >= args.max_steps:
                    break
            save()
            print("Validation...", flush=True)
            val_loader = DataLoader(validation, batch_size=args.batch_size * 2, shuffle=False, **loader_options)
            val = evaluate(model, val_loader, normalize)
            row = {"epoch": epoch, "steps": steps, "train_loss": total_loss / max(total_images, 1),
                   "train_accuracy_4class": total_correct / max(total_images, 1),
                   **{f"validation_{k}": v for k, v in val.items()}}
            history_path = run_dir / "history.csv"
            rows = []
            if history_path.exists():
                with history_path.open(encoding="utf-8", newline="") as handle:
                    rows = [r for r in csv.DictReader(handle) if int(r["epoch"]) != epoch]
            rows.append(row)
            tmp_history = history_path.with_suffix(".csv.tmp")
            with tmp_history.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            tmp_history.replace(history_path)
            print(f"  validation : loss={val['loss']:.4f} ; acc 4 classes={val['accuracy_4class']:.4f} ; "
                  f"AUC={val['auc']:.4f} ; AUC ponderee={val['weighted_auc']:.4f}", flush=True)
            if val["weighted_auc"] > best_score:
                best_score = val["weighted_auc"]
                atomic_save({"model_name": args.model, "model_state_dict": model.state_dict(),
                             "epoch": epoch, "validation": val, "config": config}, run_dir / "best.pt")
                print("  nouveau meilleur modele -> best.pt", flush=True)
            if args.max_steps is not None and steps_this_run >= args.max_steps:
                print("Test limite termine.", flush=True)
                return
            epoch += 1
            step_in_epoch = total_correct = total_images = 0
            total_loss = 0.0
            save()
    except KeyboardInterrupt:
        print("\nInterruption : reprendre avec --resume (dernier checkpoint conserve).", flush=True)
        raise
    print("Entrainement termine ; test interne non utilise.", flush=True)


if __name__ == "__main__":
    main()
