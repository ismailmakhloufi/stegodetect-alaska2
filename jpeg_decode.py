"""Decodage JPEG sans arrondi : coefficients DCT -> YCbCr flottant -> RGB flottant.

Pillow arrondit les pixels en entiers 8 bits, ce qui peut masquer les modifications
+-1 des coefficients DCT (J-UNIWARD). Ici on reconstruit l'image a partir des
coefficients DCT dequantifies, en virgule flottante, sans arrondi ni ecretage.
Methode inspiree de decode_bgr_from_dct (BloodAxe/Kaggle-2020-Alaska2, licence MIT).
"""

import jpeglib
import numpy as np


def _dct_matrix():
    m = np.zeros((8, 8), dtype=np.float64)
    for k in range(8):
        scale = np.sqrt(1 / 8) if k == 0 else np.sqrt(2 / 8)
        for n in range(8):
            m[k, n] = scale * np.cos(np.pi * (2 * n + 1) * k / 16)
    return m


DCT = _dct_matrix()


def _idct_blocks(coefficients, table):
    """coefficients : (blocs_h, blocs_l, 8, 8) quantifies ; table : (8, 8)."""
    dequantized = coefficients.astype(np.float64) * table
    # Bloc spatial = M^T . D . M (DCT-II orthonormale inverse), puis decalage de niveau +128.
    blocks = np.einsum("ki,abkl,lj->abij", DCT, dequantized, DCT, optimize=True) + 128.0
    h, w = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(h * 8, w * 8)


def decode_ycbcr(path):
    """Renvoie un tableau float32 (3, H, W) : Y, Cb, Cr non arrondis, echelle 0-255."""
    jpeg = jpeglib.read_dct(str(path))
    if jpeg.Cb is None or jpeg.Cb.shape != jpeg.Y.shape or jpeg.Cr.shape != jpeg.Y.shape:
        raise ValueError(f"Sous-echantillonnage de chrominance non pris en charge : {path}")
    tables = jpeg.qt
    numbers = jpeg.quant_tbl_no
    channels = [_idct_blocks(c, tables[numbers[i]]) for i, c in enumerate((jpeg.Y, jpeg.Cb, jpeg.Cr))]
    return np.stack(channels).astype(np.float32)


def ycbcr_to_rgb(ycbcr):
    """Conversion JFIF en flottant (sans arrondi). Entree/sortie (3, H, W), echelle 0-255."""
    y, cb, cr = ycbcr[0], ycbcr[1] - 128.0, ycbcr[2] - 128.0
    return np.stack([y + 1.402 * cr,
                     y - 0.344136 * cb - 0.714136 * cr,
                     y + 1.772 * cb]).astype(np.float32)


def decode_rgb_unrounded(path):
    """RGB float32 (3, H, W) dans ~[0, 1], sans arrondi ni ecretage."""
    return ycbcr_to_rgb(decode_ycbcr(path)) / 255.0
