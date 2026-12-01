"""Avaliação da Etapa A na validação do ChainSkins (300 imagens, 5 mapas que não estão no treino).

Para cada imagem e cada perturbação (deslocamento e escala como FOV/viewmodel_offset; JPEG como vídeo),
compara três formas de obter a máscara da arma com o gabarito (máscara do ChainSkins sem as mãos):
  - fixa:      molde e mãos na posição canônica, sem encaixe (é o que "tirar uma região fixa" faria);
  - molde:     molde e mãos encaixados por chanfro (padrão de segment());
  - superpix:  molde encaixado + ajuste fino por superpixels (opção refine=True).
Métrica: IoU (interseção / união), como no glossário do LAPIX. Também mede o erro do encaixe.

Uso:   python -m src.segmentation.evaluate [--limit N]
Saída: reports/segmentacao/{por_imagem.csv, resumo.csv, exemplos.jpg, config.json}
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.segmentation.segment import (REFUSE_BELOW, Reference, align, clean, edge_map, overlay,
                                      refine_with_superpixels, segment, warp_image, warp_mask)

LABELS = Path("data/renders/chainskins/labels.csv")
OUT = Path("reports/segmentacao")
# (nome, s, dx, dy, qualidade_jpeg)
PERTURBATIONS = [
    ("nenhuma", 1.00, 0, 0, None),
    ("desloc 30 px", 1.00, 30, -20, None),
    ("desloc 60 px", 1.00, -60, 40, None),
    ("escala 0,90", 0.90, 0, 0, None),
    ("escala 1,10", 1.10, 0, 0, None),
    ("escala 0,85 + desloc", 0.85, 50, 30, None),
    ("escala 1,15 + desloc", 1.15, -50, -30, None),
    ("JPEG 30", 1.00, 0, 0, 30),
]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def perturb(img, gt, ref, s, dx, dy, q):
    img = warp_image(img, s, dx, dy)
    if q:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    gt_vm = warp_mask(gt, s, dx, dy)
    return img, gt_vm, gt_vm & ~warp_mask(ref.hands, s, dx, dy)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="usar só N imagens de validação (teste rápido)")
    args = ap.parse_args()

    ref = Reference.load()
    df = pd.read_csv(LABELS)
    val = df[df["split"] == "val"].reset_index(drop=True)
    if args.limit:
        val = val.sample(args.limit, random_state=1).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fixed_weapon = ref.template & ~ref.hands

    rows, examples = [], {}
    for _, r in tqdm(val.iterrows(), total=len(val), desc="validação"):
        img0 = cv2.imread(r["file"])
        gt0 = cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE) > 127
        for name, s, dx, dy, q in PERTURBATIONS:
            img, gt_vm, gt_w = perturb(img0, gt0, ref, s, dx, dy, q)
            t = time.time()
            (es, edx, edy), score = align(edge_map(img), ref)
            vm_t = warp_mask(ref.template, es, edx, edy)
            hands = warp_mask(ref.hands, es, edx, edy)
            w_t = clean(vm_t & ~hands)
            vm_s = clean(refine_with_superpixels(img, vm_t))
            w_s = clean(vm_s & ~hands)
            dt = time.time() - t
            vis = float(w_t.sum() / (ref.weapon_area * es * es))
            rows.append({
                "file": r["file"], "label": r["label"], "map": r["map"], "wear": r["wear"],
                "paint_type": r["paint_type"], "perturbacao": name,
                "iou_arma_fixa": iou(fixed_weapon, gt_w), "iou_arma_molde": iou(w_t, gt_w),
                "iou_arma_superpix": iou(w_s, gt_w), "iou_viewmodel_superpix": iou(vm_s, gt_vm),
                "erro_s": abs(es - s), "erro_desloc_px": float(np.hypot(edx - dx, edy - dy)),
                "chamfer": score, "visible_frac": vis, "recusa": vis < REFUSE_BELOW, "tempo_s": dt,
            })
            if r["label"] == "AK-47 | Asiimov" and r["wear"] == "Factory New" and name not in examples:
                examples[name] = overlay(img, segment(img, ref))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "por_imagem.csv", index=False, float_format="%.4f")
    cols = ["iou_arma_fixa", "iou_arma_molde", "iou_arma_superpix", "iou_viewmodel_superpix",
            "erro_s", "erro_desloc_px", "visible_frac", "recusa", "tempo_s"]
    order = [p[0] for p in PERTURBATIONS]
    summary = res.groupby("perturbacao")[cols].mean().reindex(order)
    summary["iou_arma_molde_p10"] = res.groupby("perturbacao")["iou_arma_molde"].quantile(0.1).reindex(order)
    summary.to_csv(OUT / "resumo.csv", float_format="%.4f")
    res[res["perturbacao"] == "nenhuma"].groupby("paint_type")[["iou_arma_molde", "iou_arma_superpix"]].mean() \
        .to_csv(OUT / "por_tipo.csv", float_format="%.4f")
    res[res["perturbacao"] == "nenhuma"].groupby("map")[["iou_arma_molde", "iou_arma_superpix", "erro_desloc_px"]] \
        .mean().to_csv(OUT / "por_mapa.csv", float_format="%.4f")

    if examples:
        tiles = [cv2.resize(examples[n][420:, 560:], (680, 330)) for n in order if n in examples]
        for tile, n in zip(tiles, [n for n in order if n in examples]):
            cv2.putText(tile, n, (10, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(OUT / "exemplos.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    (OUT / "config.json").write_text(json.dumps({
        "n_imagens": int(len(val)), "perturbacoes": PERTURBATIONS, "refuse_below": REFUSE_BELOW,
        "referencia": json.loads(Path("configs/segmentation/reference.json").read_text())}, indent=2,
        ensure_ascii=False))
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
