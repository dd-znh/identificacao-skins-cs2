"""Runs the full cascade (A -> B -> C) on labelled real images and reports top-1/3/5.

Cascade: Stage A (segment) -> Stage B (tudo + RF, predict_proba) -> Stage C (SIFT with the position filter,
re-ranking the top-5 with the weight w chosen on ChainSkins validation, see reports/etapa_c/melhores.csv).
Stage B runs twice: on the single best Stage A fit, and averaged over the N_CANDIDATES best distinct fits.
Stage C always uses the single best fit.

Each folder needs a labels.csv with at least the columns file,label (file relative to the folder). If it
also has a pose column, metrics are reported for all images and for the in-scope ones (pose == repouso).

Usage:  python -m src.eval.real data/val_real/youtube_10 data/val_real/ingame --out reports/val_real
Output: <out>/ (predicoes.csv, metricas.csv and one segmentation overlay per image)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.color_texture.classifier import SkinClassifier
from src.eval.metrics import evaluate
from src.keypoints.evaluate import rerank
from src.keypoints.matcher import RefDB, query_features
from src.segmentation.segment import FRAME_H, FRAME_W, N_CANDIDATES, overlay, segment

W_SIFT = 0.1   # row "B tudo_RF + C (sift, posicao)" in reports/etapa_c/melhores.csv
IN_SCOPE = "repouso"


def run(folders: list[Path], out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    clf = SkinClassifier.load() if SkinClassifier.path().exists() else SkinClassifier.train()
    db = RefDB.build("sift")
    classes = clf.classes

    rows, p_b, p_k, matches = [], [], [], []
    for folder in folders:
        labels = pd.read_csv(folder / "labels.csv")
        for _, r in labels.iterrows():
            bgr = cv2.imread(str(folder / r["file"]))
            if bgr.shape[:2] != (FRAME_H, FRAME_W):
                bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
            seg = segment(bgr, clf.ref, n_candidates=N_CANDIDATES)
            name = f"{folder.name}__{Path(r['file']).stem}"
            cv2.imwrite(str(out / f"seg_{name}.jpg"), overlay(bgr, seg))
            p = clf.predict_proba(bgr, seg.transform)
            pk = clf.predict_proba_multi(bgr, [t for t, _ in seg.candidates])
            q, _ = query_features(bgr, seg.transform, clf.ref, "sift")
            top5 = [classes[i] for i in np.argsort(-p)[:5]]
            sc = db.score_classes(q, top5, modes=("posicao",))
            m = np.array([sc[c]["posicao"][0] if c in sc else 0 for c in classes])
            final = rerank(p[None], m[None], W_SIFT)[0]
            rank_b = [classes[i] for i in np.argsort(-p)]
            rank_c = [classes[i] for i in np.argsort(-final)]
            s, dx, dy = seg.transform
            rows.append({"image": name, "label": r["label"], "pose": r.get("pose", IN_SCOPE),
                         "s": s, "dx": dx, "dy": dy, "chamfer": round(seg.chamfer, 2),
                         "visible_frac": round(seg.visible_frac, 2), "refused": seg.refused,
                         "sift_pts": len(q.xy), "p_max": round(float(p.max()), 3),
                         "pos_b": rank_b.index(r["label"]) + 1, "pos_cascata": rank_c.index(r["label"]) + 1,
                         "pos_b_k": int((pk > pk[classes.index(r["label"])]).sum()) + 1,
                         "p_max_k": round(float(pk.max()), 3),
                         "top5_cascata": " / ".join(c.replace("AK-47 | ", "") for c in rank_c[:5])})
            p_b.append(p)
            p_k.append(pk)
            matches.append(m)

    pred = pd.DataFrame(rows)
    pred.to_csv(out / "predicoes.csv", index=False)
    y = pred["label"].map(classes.index).to_numpy()
    p_b, p_c = np.array(p_b), rerank(np.array(p_b), np.array(matches), W_SIFT)
    met = []
    for subset, sel in [("todas", np.ones(len(pred), bool)), ("escopo", (pred["pose"] == IN_SCOPE).to_numpy())]:
        for sistema, p in [("B tudo + RF", p_b), (f"B + C SIFT posicao (w={W_SIFT:g})", p_c),
                           (f"B media de {N_CANDIDATES} encaixes", np.array(p_k))]:
            met.append({"subconjunto": subset, "sistema": sistema, **evaluate(y[sel], p[sel], len(classes))})
    met = pd.DataFrame(met)
    met.to_csv(out / "metricas.csv", index=False, float_format="%.4f")
    return pred, met


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("reports/val_real"))
    args = ap.parse_args()
    pred, met = run(args.folders, args.out)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(pred.to_string(index=False))
        print()
        print(met[["subconjunto", "sistema", "n", "top1", "top3", "top5"]].to_string(index=False))


if __name__ == "__main__":
    main()
