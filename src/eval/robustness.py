"""Protocolo fixo de robustez: os classificadores treinados nas imagens de treino (sem perturbação) são
avaliados nas imagens de validação perturbadas como as imagens reais serão (deslocamento e escala, como
FOV/viewmodel_offset; JPEG forte, como vídeo). As perturbações são as mesmas da avaliação da Etapa A.

Compara dois modos de obter a região da arma (ver src/color_texture/baseline.py):
- gt:      ROI fixa + máscara exata do ChainSkins (com braços), perturbada junto com a imagem;
- etapa_a: Etapa A rodando na imagem perturbada (encaixe do molde) + arma alinhada, sem mãos.
Serve também, depois, para a CNN (Etapa D), que deve ser avaliada com o mesmo protocolo.

Uso:   python -m src.eval.robustness [--limit N]
Saída: reports/etapa_b/robustez.csv e robustez_top1.csv
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.color_texture.baseline import LABELS, fit_proba, load_features, models, stack
from src.color_texture.features import ROI, ROI_SIZE, canonical_view, extract_all, _crop
from src.eval.metrics import evaluate
from src.segmentation.evaluate import PERTURBATIONS, perturb
from src.segmentation.segment import Reference, align, edge_map

OUT = Path("reports/etapa_b")
COMBOS = [("hsv", "RF"), ("hsv_zonas", "RF"), ("hog", "RF"), ("hog", "kNN"), ("hsv+gabor", "RF"),
          ("tudo", "RF"), ("tudo+zonas", "RF")]
PARTS = {"hsv": ["hsv"], "hsv_zonas": ["hsv_zonas"], "hog": ["hog"], "hsv+gabor": ["hsv", "gabor"],
         "tudo": ["hsv", "hog", "gabor"], "tudo+zonas": ["hsv", "hsv_zonas", "hog", "gabor"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    df = pd.read_csv(LABELS)
    classes = sorted(df["label"].unique())
    y = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr = (df["split"] == "train").to_numpy()
    val = df[~tr]
    if args.limit:
        val = val.sample(args.limit, random_state=1)
    yv = y[val.index.to_numpy()]

    # treina uma vez por modo e combinação, nas imagens de treino sem perturbação
    trained = {}
    for mode in ("gt", "etapa_a"):
        feats = load_features(df, mode)
        for fs, clf in COMBOS:
            model = models()[clf]
            fit_proba(model, stack(feats, PARTS[fs])[tr], y[tr], stack(feats, PARTS[fs])[:1], len(classes))
            trained[(mode, fs, clf)] = model

    ref = Reference.load()
    feats_pert = {(mode, p[0]): [] for mode in ("gt", "etapa_a") for p in PERTURBATIONS}
    for _, r in tqdm(val.iterrows(), total=len(val), desc="perturbações"):
        img0 = cv2.imread(r["file"])
        gt0 = cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE) > 127
        for name, s, dx, dy, q in PERTURBATIONS:
            img, gt_vm, _ = perturb(img0, gt0, ref, s, dx, dy, q)
            feats_pert[("gt", name)].append(extract_all(_crop(img, cv2.INTER_AREA),
                                                        _crop(gt_vm.astype(np.uint8) * 255, cv2.INTER_NEAREST)))
            transform, _ = align(edge_map(img), ref)
            feats_pert[("etapa_a", name)].append(extract_all(*canonical_view(img, transform, ref)))

    rows = []
    for (mode, name), lst in feats_pert.items():
        F = {k: np.stack([d[k] for d in lst]) for k in lst[0]}
        for fs, clf in COMBOS:
            model = trained[(mode, fs, clf)]
            proba = np.zeros((len(lst), len(classes)))
            cls = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
            proba[:, cls] = model.predict_proba(stack(F, PARTS[fs]))
            rows.append({"modo": mode, "caracteristicas": fs, "classificador": clf, "perturbacao": name,
                         **evaluate(yv, proba, len(classes))})

    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustez.csv", index=False, float_format="%.4f")
    order = [p[0] for p in PERTURBATIONS]
    piv = res.pivot_table(index=["modo", "caracteristicas", "classificador"], columns="perturbacao",
                          values="top1")[order]
    piv.to_csv(OUT / "robustez_top1.csv", float_format="%.3f")
    pd.set_option("display.width", 250)
    print(piv.round(2).to_string())


if __name__ == "__main__":
    main()
