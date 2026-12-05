# StegoDetect — stéganalyse JPEG sur ALASKA2

Détection d'images JPEG contenant un message caché sur le jeu
[ALASKA2](https://www.kaggle.com/competitions/alaska2-image-steganalysis/data).
Il y a 4 classes : Cover (image originale), JMiPOD, JUNIWARD et UERD (trois algorithmes de stéganographie).

Modèle retenu : **EfficientNet-B2 préentraîné sur ImageNet** (`timm`), entraîné sur
40 000 groupes d'images avec un décodage JPEG sans arrondi. La prédiction est la moyenne
sur les 8 orientations de l'image (TTA).

## Résultats

Test interne : 12 000 images, évalué une seule fois. Le seuil binaire est fixé sur la validation.

| Tâche | AUC | AUC pondérée (Kaggle) | Accuracy | F1 macro |
|---|---|---|---|---|
| Binaire Cover vs Stego | 0,761 | 0,829 | 0,601 | 0,591 |
| 4 classes | — | — | 0,567 | 0,552 |

AUC Cover contre chaque algorithme : JMiPOD 0,874 · UERD 0,891 · JUNIWARD 0,519.
JUNIWARD reste quasiment indétectable par ce modèle.

| Matrice de confusion (4 classes) | Courbes ROC par algorithme |
|---|---|
| ![](reports/test/confusion_4classes.png) | ![](reports/test/roc_par_algorithme.png) |

Le rapport complet est dans [`rapport.tex`](rapport.tex). Il couvre le protocole, l'échec de SRNet,
toutes les expériences et la discussion.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `audit_dataset.py` | Contrôle des images : nombre, dimensions, erreurs de décodage |
| `split_20k_dataset.py` | Découpage 20 000 groupes → `splits/dataset-20k` (train/validation/test, 70/15/15) |
| `make_train_40k.py` | Entraînement étendu → `splits/train-40k` (validation et test inchangés) |
| `stego_data.py` | Dataset PyTorch qui lit les listes CSV |
| `jpeg_decode.py` | Décodage JPEG depuis les coefficients DCT, sans arrondi |
| `train_efficientnet.py` | Entraînement avec reprise possible (`--resume`) |
| `analyze_efficientnet.py` | Analyse d'un modèle par algorithme et par qualité JPEG |
| `evaluate_full.py` | Évaluation complète (TTA, seuil, combinaison de modèles) |
| `combine_probs.py` | Comparaison de toutes les combinaisons de modèles |
| `final_test_report.py` | Évaluation finale : métriques, matrices de confusion, courbes ROC |
| `splits/` | Listes d'images utilisées (découpage par groupe : les 4 versions d'une image restent ensemble) |
| `reports/` | Résultats JSON et figures |

Ce qui n'est pas inclus :
- les images : téléchargez-les depuis Kaggle et placez-les dans `data/Cover`, `data/JMiPOD`, `data/JUNIWARD` et `data/UERD` ;
- les modèles entraînés (`runs/`), trop volumineux.

## Installation

Python 3.12, GPU NVIDIA. Dans PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

L'index CUDA est nécessaire : sans lui, pip peut installer une version de torch sans GPU.

## Reproduire le modèle final

```powershell
# 1. Entraînement (4 époques)
.\.venv\Scripts\python -u train_efficientnet.py --model efficientnet_b2 --decoder dct --epochs 4 `
    --train-csv splits/train-40k/images.csv --output-dir runs/effnet-b2-40k

# 2. Choix du seuil sur la validation
.\.venv\Scripts\python -u evaluate_full.py --checkpoints runs/effnet-b2-40k/best.pt --tta 8 `
    --output reports/eval/val-b2-tta8.json

# 3. Évaluation finale sur le test (une seule fois), avec le seuil de l'étape 2
.\.venv\Scripts\python -u final_test_report.py --checkpoint runs/effnet-b2-40k/best.pt --tta 8 `
    --threshold 0.7555624842643738 --output-dir reports/test
```

Les listes `splits/` sont fournies, il n'est donc pas nécessaire de relancer le découpage.
Pour le refaire : `split_20k_dataset.py` puis `make_train_40k.py`, avec la graine 42.

## Options utiles de `train_efficientnet.py`

| Option | Valeurs | Effet |
|---|---|---|
| `--model` | `efficientnet_b0`, `efficientnet_b2`, ... | Architecture `timm` |
| `--decoder` | `pillow`, `dct` | Décodage standard ou sans arrondi |
| `--stem-stride` | `2`, `1` | `1` = pleine résolution (mémoire ×4) |
| `--batching` | `random`, `pairs` | `pairs` est déconseillé : BatchNorm compare les versions d'une même image dans le lot |
| `--resume` | — | Reprend `last.pt` avec la même configuration |
| `--max-steps`, `--max-validation-images` | entier | Test technique court |

## Métriques

- **Score binaire** = 1 − P(Cover).
- **AUC pondérée** : métrique de la compétition Kaggle. La zone TPR ∈ [0 ; 0,4] compte double. Un modèle au hasard obtient environ 0,59, pas 0,5.
- **Accuracy binaire** : le seuil est choisi sur la validation (indice de Youden), jamais sur le test.
