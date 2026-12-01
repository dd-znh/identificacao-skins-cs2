"""Avaliação da Etapa C na validação do ChainSkins (300 imagens, 5 mapas fora do treino).

Parte 1 (padrão): sem perturbação.
  - C sozinha: cada skin pontuada pelo nº de bons casamentos com a melhor referência dela (SIFT e ORB; filtros
    "lowe", "posicao", "ransac"). Mostra onde os pontos de interesse funcionam (por paint_type).
  - B + C: a Etapa B dá o top-5; a C reordena esses 5 com  score = p_B + w * casamentos / max(casamentos dos 5).
    w = 0 é a B pura; w grande é a C pura dentro do top-5. w é escolhido na validação (ajuste de parâmetro).
    Duas Bs: "tudo + RF" (modelo da cascata) e "HSV por zonas + Gabor + RF" (só cor e textura, sem HoG), para
    medir a complementaridade cor x pontos de interesse.
Parte 2 (--perturb): as 8 perturbações do protocolo, só com SIFT reordenando o top-5 das duas Bs.

Uso:   python -m src.keypoints.evaluate            (parte 1)
       python -m src.keypoints.evaluate --perturb  (parte 2)
Saída: reports/etapa_c/
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.color_texture.baseline import FEATURE_SETS, LABELS, fit_proba, load_features, models, stack
from src.color_texture.features import canonical_view, extract_all
from src.eval.metrics import by_group, evaluate
from src.keypoints.matcher import GEO_MODES, RefDB, draw_explanation, query_features
from src.segmentation.evaluate import PERTURBATIONS, perturb
from src.segmentation.segment import Reference, align, edge_map

OUT = Path("reports/etapa_c")
CACHE = Path("data/features")
B_MODELS = {"tudo_RF": ("tudo", "RF"), "cor_RF": ("hsv_zonas+gabor", "RF")}
WEIGHTS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 1000.0]
TOP_K = 5


def rerank(p_b: np.ndarray, matches: np.ndarray, w: float, k: int = TOP_K) -> np.ndarray:
    """Reordena o top-k da B. Devolve um 'score' (n, C) cuja ordem é o ranking final; fora do top-k mantém a B."""
    out = p_b.copy() - 10.0                       # classes fora do top-k ficam abaixo de todas as do top-k
    top = np.argsort(-p_b, axis=1)[:, :k]
    for i, cand in enumerate(top):
        m = matches[i, cand].astype(float)
        out[i, cand] = p_b[i, cand] + w * m / max(m.max(), 1.0)
    return out


def b_probas(df, y, tr, va, classes) -> dict[str, np.ndarray]:
    feats = load_features(df, "etapa_a")
    return {name: fit_proba(models()[clf], stack(feats, FEATURE_SETS[fs])[tr], y[tr],
                            stack(feats, FEATURE_SETS[fs])[va], len(classes))
            for name, (fs, clf) in B_MODELS.items()}


def part1(df, y, tr, va, classes, val) -> None:
    ref = Reference.load()
    al = pd.read_csv(CACHE / "alinhamento_etapa_a.csv").set_index("file")
    scores, n_pts, times = {}, {}, {}
    for method in ("sift", "orb"):
        cache = CACHE / f"etapa_c_scores_{method}.npz"
        db = RefDB.build(method)
        if cache.exists():
            z = np.load(cache)
            scores[method], n_pts[method], times[method] = z["scores"], z["n_pts"], float(z["t"])
            continue
        S = np.zeros((len(val), len(classes), len(GEO_MODES)), np.int32)
        P = np.zeros(len(val), np.int32)
        t0 = time.time()
        for i, f in enumerate(tqdm(val["file"], desc=f"C {method} (20 skins)", mininterval=30)):
            a = al.loc[f]
            q, _ = query_features(cv2.imread(f), (a["s"], a["dx"], a["dy"]), ref, method)
            P[i] = len(q.xy)
            sc = db.score_classes(q)
            for j, c in enumerate(classes):
                S[i, j] = [sc[c][m][0] for m in GEO_MODES]
        t = (time.time() - t0) / len(val)
        np.savez(cache, scores=S, n_pts=P, t=t)
        scores[method], n_pts[method], times[method] = S, P, t

    yv, dv = y[va], df[va]
    rows = []
    for method, S in scores.items():
        for g, mode in enumerate(GEO_MODES):
            rows.append({"sistema": f"C sozinha ({method}, {mode})", **evaluate(yv, S[:, :, g].astype(float), len(classes))})
    pb = b_probas(df, y, tr, va, classes)
    for name, p in pb.items():
        rows.append({"sistema": f"B {name}", **evaluate(yv, p, len(classes))})
        for method, S in scores.items():
            for g, mode in enumerate(GEO_MODES):
                for w in WEIGHTS[1:]:
                    rows.append({"sistema": f"B {name} + C ({method}, {mode})", "w": w,
                                 **evaluate(yv, rerank(p, S[:, :, g], w), len(classes))})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "resultados.csv", index=False, float_format="%.4f")

    # melhor w por sistema (escolhido na validação)
    best = res.sort_values(["top1", "top3"], ascending=False).groupby("sistema", sort=False).head(1)
    best = best.sort_values("top1", ascending=False)
    best.to_csv(OUT / "melhores.csv", index=False, float_format="%.4f")

    # complementaridade por tipo de pintura: cor sozinha, SIFT sozinho, cor + SIFT
    s_pos = scores["sift"][:, :, GEO_MODES.index("posicao")]
    w_cor = float(best[best["sistema"] == "B cor_RF + C (sift, posicao)"]["w"].iloc[0])
    w_tudo = float(best[best["sistema"] == "B tudo_RF + C (sift, posicao)"]["w"].iloc[0])
    groups = dv["paint_type"].to_numpy()
    tab = []
    for label, p in [("cor (HSV zonas + Gabor, RF)", pb["cor_RF"]), ("SIFT sozinho (posição)", s_pos.astype(float)),
                     (f"cor + SIFT (w={w_cor:g})", rerank(pb["cor_RF"], s_pos, w_cor)),
                     ("tudo + RF", pb["tudo_RF"]), (f"tudo + RF + SIFT (w={w_tudo:g})", rerank(pb["tudo_RF"], s_pos, w_tudo))]:
        g = by_group(yv, p, groups)[["grupo", "n", "top1", "top5"]]
        g.insert(0, "sistema", label)
        tab.append(g)
    pts = pd.DataFrame({"grupo": groups, "pontos_sift": n_pts["sift"], "pontos_orb": n_pts["orb"]}) \
        .groupby("grupo").mean().round(0)
    comp = pd.concat(tab).pivot_table(index="grupo", columns="sistema", values="top1").join(pts)
    comp.to_csv(OUT / "por_tipo.csv", float_format="%.3f")

    # exemplo de explicação: uma camuflagem que a cor confunde
    db = RefDB.build("sift")
    f = "data/renders/chainskins/val/ak_47__predator/cs_italy__f0.25__s1.jpg"
    a = al.loc[f]
    q, crop = query_features(cv2.imread(f), (a["s"], a["dx"], a["dy"]), ref, "sift")
    sc = db.score_classes(q, modes=("posicao",))
    for c in sorted(sc, key=lambda c: -sc[c]["posicao"][0])[:2]:
        vis = draw_explanation(crop, q, db, sc[c]["posicao"][1])
        tag = c.split("| ")[1].lower().replace(" ", "_")
        cv2.imwrite(str(OUT / f"exemplo_predator_vs_{tag}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])

    (OUT / "config.json").write_text(json.dumps({
        "lowe_ratio": 0.8, "top_k": TOP_K, "weights": WEIGHTS, "b_models": B_MODELS,
        "tempo_por_consulta_20_skins_s": times, "pontos_medios": {m: float(p.mean()) for m, p in n_pts.items()},
        "n_referencias": 600, "n_val": int(va.sum())}, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 220)
    print(best[["sistema", "w", "top1", "top3", "top5", "f1"]].round(3).to_string(index=False))
    print(comp.round(2).to_string())


def part2(df, y, tr, va, classes, val) -> None:
    ref = Reference.load()
    db = RefDB.build("sift")
    feats = load_features(df, "etapa_a")
    trained = {}
    for name, (fs, clf) in B_MODELS.items():
        m = models()[clf]
        fit_proba(m, stack(feats, FEATURE_SETS[fs])[tr], y[tr], stack(feats, FEATURE_SETS[fs])[:1], len(classes))
        trained[name] = (m, fs)
    best = pd.read_csv(OUT / "melhores.csv").set_index("sistema")["w"]
    rows = []
    yv = y[va]
    for pname, s, dx, dy, q in PERTURBATIONS:
        pb = {n: [] for n in trained}
        S = np.zeros((len(val), len(classes), len(GEO_MODES)), np.int32)
        for i, (_, r) in enumerate(tqdm(val.iterrows(), total=len(val), desc=pname, mininterval=30)):
            img, _, _ = perturb(cv2.imread(r["file"]), cv2.imread(r["mask"], 0) > 127, ref, s, dx, dy, q)
            transform, _ = align(edge_map(img), ref)
            F = extract_all(*canonical_view(img, transform, ref))
            cands = set()
            for n, (m, fs) in trained.items():
                p = np.zeros(len(classes))
                cls = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
                p[cls] = m.predict_proba(stack({k: v[None] for k, v in F.items()}, FEATURE_SETS[fs]))[0]
                pb[n].append(p)
                cands |= {classes[j] for j in np.argsort(-p)[:TOP_K]}
            qf, _ = query_features(img, transform, ref, "sift")
            sc = db.score_classes(qf, sorted(cands))
            for c, d in sc.items():
                S[i, classes.index(c)] = [d[m][0] for m in GEO_MODES]
        for n in trained:
            p = np.stack(pb[n])
            rows.append({"perturbacao": pname, "sistema": f"B {n}", **evaluate(yv, p, len(classes))})
            for g, mode in enumerate(GEO_MODES):
                w = float(best[f"B {n} + C (sift, {mode})"])
                rows.append({"perturbacao": pname, "sistema": f"B {n} + C (sift, {mode})", "w": w,
                             **evaluate(yv, rerank(p, S[:, :, g], w), len(classes))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustez.csv", index=False, float_format="%.4f")
    piv = res.pivot_table(index="sistema", columns="perturbacao", values="top1")[[p[0] for p in PERTURBATIONS]]
    piv.to_csv(OUT / "robustez_top1.csv", float_format="%.3f")
    pd.set_option("display.width", 250)
    print(piv.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perturb", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(LABELS)
    classes = sorted(df["label"].unique())
    y = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr = (df["split"] == "train").to_numpy()
    va = ~tr
    val = df[va].reset_index(drop=True)
    (part2 if args.perturb else part1)(df, y, tr, va, classes, val)


if __name__ == "__main__":
    main()
