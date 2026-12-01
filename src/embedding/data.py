"""Etapa D: entradas da CNN, recortadas dos quadros de jogo. Só NumPy/OpenCV (sem fast.ai), para que os
recortes possam ser gerados em qualquer máquina, uma vez só, por src/embedding/prepare.py.

Duas entradas, comparadas no relatório:
- recorte:  região FIXA e larga do canto inferior direito da tela, sem nenhuma etapa clássica. É a solução
            caixa-preta pura (notebook 12.2): a rede tem de achar a arma sozinha. Também é a única entrada
            que pode funcionar fora da pose de repouso, onde a cascata deve recusar.
- canonico: pose canônica da Etapa A (desfaz escala e deslocamento do encaixe do molde) com fundo e mãos
            zerados, como a Etapa B usa. Mede se o alinhamento clássico ajuda ou atrapalha a CNN.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.color_texture.features import canonical_view
from src.segmentation.segment import FRAME_H, FRAME_W, Reference

OUT = Path("data/etapa_d")
INDEX = OUT / "index.csv"
RUNS = OUT / "runs"
CS_LABELS = Path("data/renders/chainskins/labels.csv")
PROTOTYPE = Path("configs/prototype_ak47.json")

# Recorte fixo em fração da tela (x0, y0, x1, y1). O molde do viewmodel ocupa x 0,47-0,94 e y 0,56-1,00;
# no jogo a arma aparece até ~20% maior e deslocada até ~100 px, por isso a margem vai até
# 0,40 nos dois eixos. A região tem proporção 16:9, como a tela.
CROP_FRAC = (0.40, 0.40, 1.00, 1.00)
# (altura, largura) dos recortes salvos em disco; o canônico mantém a proporção da ROI da Etapa B (940x500)
INPUT_SIZE = {"recorte": (288, 512), "canonico": (272, 512)}
INPUTS = tuple(INPUT_SIZE)


def to_frame(bgr: np.ndarray) -> np.ndarray:
    """Leva qualquer quadro para 1920x1080, como a cascata faz (estica se a proporção não for 16:9)."""
    if bgr.shape[:2] != (FRAME_H, FRAME_W):
        bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    return bgr


def _crop_box(img: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = CROP_FRAC
    return img[int(y0 * FRAME_H):int(y1 * FRAME_H), int(x0 * FRAME_W):int(x1 * FRAME_W)]


def fixed_crop(bgr: np.ndarray) -> np.ndarray:
    h, w = INPUT_SIZE["recorte"]
    return cv2.resize(_crop_box(to_frame(bgr)), (w, h), interpolation=cv2.INTER_AREA)


def fixed_crop_mask(mask: np.ndarray) -> np.ndarray:
    """Mesmo recorte para uma máscara booleana em 1920x1080 (usado no Grad-CAM para medir onde a rede olha)."""
    h, w = INPUT_SIZE["recorte"]
    m = _crop_box(mask.astype(np.uint8) * 255)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127


def canonical_crop(bgr: np.ndarray, transform: tuple, ref: Reference) -> np.ndarray:
    """Pose canônica da Etapa A, só a arma (fundo e mãos zerados), em resolução cheia e depois reduzida."""
    crop, mask = canonical_view(bgr, transform, ref, size=None)
    crop = np.where(mask[..., None] > 0, crop, 0).astype(np.uint8)
    h, w = INPUT_SIZE["canonico"]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)


def class_names() -> list[str]:
    """Mesma ordem das classes da cascata (SkinClassifier.classes): ordem alfabética dos rótulos."""
    return sorted(pd.read_csv(CS_LABELS)["label"].unique())


def paint_types() -> dict[str, str]:
    return {s["name"]: s["paint_type"] for s in json.loads(PROTOTYPE.read_text())["skins"]}
