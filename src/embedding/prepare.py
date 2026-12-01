"""Etapa D: gera, uma vez, os recortes que a CNN usa em treino e avaliação, e um índice único (index.csv).

Conjuntos (coluna set):
- train / val:  ChainSkins, split por mapa (o mesmo da cascata);
- pert:         as 300 imagens de validação com as 8 perturbações do protocolo fixo (src/eval/robustness.py,
                as mesmas da Etapa A), para avaliar a CNN igual à cascata;
- val_real:     pastas em data/val_real/*/labels.csv (YouTube e capturas no jogo, coluna pose);
- test:         pastas em data/test_real/ com labels.csv, quando existirem. Só avaliação.

Na entrada "canonico" a Etapa A roda em cada quadro (inclusive no perturbado). Nas imagens reais guardo os
5 melhores encaixes (cand 0-4), como a cascata faz desde 17/11, para a CNN também poder tirar a média.

Uso:   python -m src.embedding.prepare [--inputs recorte canonico] [--jobs 16]
Saída: data/etapa_d/{recorte,canonico}/<set>/*.jpg e data/etapa_d/index.csv
"""
import argparse
import re
import time
from pathlib import Path

import cv2
import pandas as pd
from joblib import Parallel, delayed

from src.embedding.data import (CS_LABELS, INDEX, INPUTS, OUT, canonical_crop, class_names, fixed_crop,
                                paint_types, to_frame)
from src.segmentation.evaluate import PERTURBATIONS
from src.segmentation.segment import N_CANDIDATES, Reference, align, edge_map, segment, warp_image

NO_PERTURBATION = ("nenhuma", 1.0, 0, 0, None)
_REF = None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _ref() -> Reference:
    global _REF
    if _REF is None:
        _REF = Reference.load()
    return _REF


def process(src: dict, inputs: list[str]) -> list[dict]:
    """Um quadro de origem -> recortes de cada variante (perturbação) e de cada entrada."""
    cv2.setNumThreads(1)
    ref = _ref()
    img0 = to_frame(cv2.imread(src["path"], cv2.IMREAD_COLOR))
    rows = []
    for name, s, dx, dy, q in src["variants"]:
        img = img0
        if name != "nenhuma":
            img = warp_image(img0, s, dx, dy)
            if q:
                img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        for inp in inputs:
            if inp == "recorte":
                crops = [(0, fixed_crop(img), (1.0, 0.0, 0.0), float("nan"))]
            else:
                if src["n_cand"] > 1:
                    cands = segment(img, ref, n_candidates=src["n_cand"]).candidates
                else:
                    cands = [align(edge_map(img), ref)]
                crops = [(k, canonical_crop(img, t, ref), t, ch) for k, (t, ch) in enumerate(cands)]
            for k, crop, (ts, tdx, tdy), chamfer in crops:
                stem = src["group"] + ("" if name == "nenhuma" else f"__{_slug(name)}")
                stem += f"__c{k}" if inp == "canonico" else ""
                out = OUT / inp / src["set"] / f"{stem}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"input": inp, "set": src["set"], "perturbation": name, "group": src["group"],
                             "cand": k, "file": str(out), **src["meta"],
                             "s": round(ts, 4), "dx": tdx, "dy": tdy, "chamfer": round(chamfer, 3)})
    return rows


def sources() -> list[dict]:
    classes, ptype = set(class_names()), paint_types()
    srcs = []
    cs = pd.read_csv(CS_LABELS)
    for _, r in cs.iterrows():
        group = Path(r["file"]).parent.name + "__" + Path(r["file"]).stem
        meta = {"label": r["label"], "paint_type": r["paint_type"], "map": r["map"], "wear": r["wear"],
                "pose": "repouso", "source": "chainskins", "mask": r["mask"]}
        if r["split"] == "train":
            srcs.append({"path": r["file"], "set": "train", "group": group, "meta": meta,
                         "variants": [NO_PERTURBATION], "n_cand": 1})
        else:
            srcs.append({"path": r["file"], "set": "val", "group": group, "meta": meta,
                         "variants": [NO_PERTURBATION], "n_cand": 1})
            srcs.append({"path": r["file"], "set": "pert", "group": group, "meta": meta,
                         "variants": PERTURBATIONS, "n_cand": 1})

    real = [("val_real", p) for p in sorted(Path("data/val_real").glob("*/labels.csv"))]
    test_root = Path("data/test_real")
    real += [("test", p) for p in sorted(test_root.glob("*/labels.csv"))]
    if (test_root / "labels.csv").exists():
        real.append(("test", test_root / "labels.csv"))
    for set_name, labels in real:
        folder = labels.parent
        for _, r in pd.read_csv(labels).iterrows():
            if r["label"] not in classes:
                print(f"aviso: {folder}/{r['file']} tem rótulo fora do protótipo ({r['label']}), ignorada")
                continue
            meta = {"label": r["label"], "paint_type": ptype.get(r["label"], ""), "map": "",
                    "wear": r.get("wear_guess", ""), "pose": r.get("pose", "repouso"), "source": folder.name,
                    "mask": ""}
            srcs.append({"path": str(folder / r["file"]), "set": set_name,
                         "group": f"{folder.name}__{Path(r['file']).stem}", "meta": meta,
                         "variants": [NO_PERTURBATION], "n_cand": N_CANDIDATES})
    return srcs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS), choices=list(INPUTS))
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    srcs = sources()
    print(f"{len(srcs)} quadros de origem; entradas: {args.inputs}")
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(process)(s, args.inputs) for s in srcs)
    df = pd.DataFrame([r for rows in out for r in rows])
    if INDEX.exists():  # mantém as entradas que não foram regeradas agora
        old = pd.read_csv(INDEX)
        df = pd.concat([old[~old["input"].isin(args.inputs)], df], ignore_index=True)
    df.to_csv(INDEX, index=False)
    print(df.groupby(["input", "set"]).size().to_string())
    print(f"índice em {INDEX} · {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
