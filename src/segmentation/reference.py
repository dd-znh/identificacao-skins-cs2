"""Etapa A, preparação: molde do viewmodel e região das mãos, calculados SÓ com as imagens de treino.

1. Molde (silhueta de referência): votação por maioria das 600 máscaras de treino do ChainSkins. A pose do
   viewmodel é idêntica em todas, então a votação dá a silhueta "canônica" de arma + braços.
2. Região das mãos: para cada grupo (mapa, desgaste), comparo pixel a pixel as imagens de skins diferentes.
   O pixel da arma muda de cor com a skin; o pixel do braço não. Desvio padrão da cor entre skins < limiar
   = braço (limiarização no domínio do valor, notebooks 02.x). Limpo com abertura/fechamento e fico com os
   componentes grandes (morfologia, aula 26/08; componentes conexos, aula 30/09).

Uso:  python -m src.segmentation.reference
Saída: configs/segmentation/{molde_viewmodel.png, maos.png, variacao_entre_skins.png, reference.json}
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LABELS = Path("data/renders/chainskins/labels.csv")
OUT = Path("configs/segmentation")
FRAME = (1080, 1920)
STD_THRESHOLD = 8.0     # desvio padrão (0-255) abaixo do qual o pixel "não muda com a skin"
MIN_SKINS = 10          # grupos (mapa, desgaste) com menos skins que isso não entram
MIN_HAND_AREA = 2000    # componentes de baixa variação menores que isso são detalhes da arma, não mão


def read(path: str, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img.shape[:2] != FRAME:
        img = cv2.resize(img, FRAME[::-1], interpolation=cv2.INTER_NEAREST)
    return img


def largest_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(lab, keep)


def build_template(train: pd.DataFrame) -> np.ndarray:
    votes = np.zeros(FRAME, np.int32)
    for m in train["mask"]:
        votes += read(m, cv2.IMREAD_GRAYSCALE) > 127
    tmpl = votes > len(train) / 2
    # a sobra da marca d'água no canto superior esquerdo não é viewmodel: fico só com o maior componente
    return largest_components(tmpl, min_area=int(tmpl.sum() * 0.5))


def build_hands(train: pd.DataFrame, template: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    stds = []
    for _, g in train.groupby(["map", "wear"]):
        if g["label"].nunique() < MIN_SKINS:
            continue
        imgs = np.stack([read(f).astype(np.float32) for f in g["file"]])
        stds.append(imgs.std(axis=0).mean(axis=-1))
    std = np.median(np.stack(stds), axis=0)
    low = (std < STD_THRESHOLD) & template
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    low = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_OPEN, k)
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, k)
    hands = largest_components(low, MIN_HAND_AREA) & template
    return hands, std, len(stds)


def main() -> None:
    df = pd.read_csv(LABELS)
    train = df[df["split"] == "train"]
    OUT.mkdir(parents=True, exist_ok=True)

    template = build_template(train)
    hands, std, n_groups = build_hands(train, template)
    weapon = template & ~hands

    cv2.imwrite(str(OUT / "molde_viewmodel.png"), template.astype(np.uint8) * 255)
    cv2.imwrite(str(OUT / "maos.png"), hands.astype(np.uint8) * 255)
    inside = std[template]
    vis = np.clip(std / np.percentile(inside, 95) * 255, 0, 255).astype(np.uint8)
    vis[~template] = 0
    cv2.imwrite(str(OUT / "variacao_entre_skins.png"), vis)

    ys, xs = np.nonzero(template)
    info = {
        "n_train_images": int(len(train)), "n_groups_variacao": n_groups, "std_threshold": STD_THRESHOLD,
        "area_molde_px": int(template.sum()), "area_maos_px": int(hands.sum()), "area_arma_px": int(weapon.sum()),
        "frac_maos_no_molde": round(float(hands.sum() / template.sum()), 4),
        "frac_std_zero_no_molde": round(float((inside == 0).mean()), 4),
        "bbox_molde_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
    }
    (OUT / "reference.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
