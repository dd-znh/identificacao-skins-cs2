"""Etapa B no estilo do notebook 11.3: características -> RF, XGBoost, kNN, SVM, MLP -> métricas.

Dois modos de obter a região da arma:
- gt:      ROI fixa + máscara exata do ChainSkins (com braços). Baseline de 05/11; é o "teto" de segmentação
           e não existe numa imagem real.
- etapa_a: usa a Etapa A (src/segmentation): arma alinhada pelo encaixe do molde e máscara SEM as mãos.
           É o modo que vale para a cascata.
Treino = mapas de treino; avaliação = mapas de validação (split por mapa, nunca por imagem).

Uso:
    python -m src.color_texture.baseline --mode etapa_a
    python -m src.color_texture.baseline --mode gt
Saída: reports/etapa_b/ (etapa_a) ou reports/baseline_classico/ (gt)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from xgboost import XGBClassifier

from src.color_texture.features import EXTRACTORS, canonical_view, extract_all, load_roi
from src.eval.metrics import by_group, evaluate, per_class, plot_confusion
from src.segmentation.segment import Reference, align, edge_map

LABELS = Path("data/renders/chainskins/labels.csv")
FEAT_DIR = Path("data/features")
OUTS = {"gt": Path("reports/baseline_classico"), "etapa_a": Path("reports/etapa_b")}
KEYS = list(EXTRACTORS)
FEATURE_SETS = {
    "hsv": ["hsv"], "hsv_zonas": ["hsv_zonas"], "hog": ["hog"], "gabor": ["gabor"],
    "hsv+gabor": ["hsv", "gabor"], "hsv_zonas+gabor": ["hsv_zonas", "gabor"],
    "tudo": ["hsv", "hog", "gabor"], "tudo+zonas": ["hsv", "hsv_zonas", "hog", "gabor"],
}


def models() -> dict:
    """Mesmos classificadores e parâmetros do 11.3 (multiclasse), com padronização das características."""
    return {
        "RF": RandomForestClassifier(random_state=1),
        "XGB": XGBClassifier(random_state=1),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "SVM": make_pipeline(StandardScaler(), svm.SVC(decision_function_shape="ovo", probability=True,
                                                       random_state=1)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(solver="lbfgs", alpha=1e-5, hidden_layer_sizes=(32, 8),
                                                             max_iter=1000, random_state=1)),
    }


def region(img_path: str, mask_path: str, mode: str, ref: Reference | None = None,
           transform: tuple | None = None, bgr: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Recorte + máscara da arma segundo o modo. Em etapa_a, roda o encaixe se o transform não vier pronto."""
    if mode == "gt":
        return load_roi(img_path, mask_path)
    bgr = cv2.imread(str(img_path)) if bgr is None else bgr
    if transform is None:
        transform, _ = align(edge_map(bgr), ref)
    return canonical_view(bgr, transform, ref)


def load_features(df: pd.DataFrame, mode: str) -> dict[str, np.ndarray]:
    """Extrai (ou lê do cache) as características de cada imagem, na ordem do DataFrame."""
    cache = FEAT_DIR / ("chainskins_features.npz" if mode == "gt" else f"chainskins_features_{mode}.npz")
    cached: dict[str, dict] = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if all(k in z for k in KEYS):
            cached = {f: {k: z[k][i] for k in KEYS} for i, f in enumerate(z["files"])}
    ref = Reference.load() if mode == "etapa_a" else None
    align_log = []
    rows = []
    for f, m in tqdm(zip(df["file"], df["mask"]), total=len(df), desc=f"características ({mode})"):
        if f not in cached:
            if mode == "etapa_a":
                bgr = cv2.imread(f)
                tr, score = align(edge_map(bgr), ref)
                align_log.append({"file": f, "s": tr[0], "dx": tr[1], "dy": tr[2], "chamfer": score})
                cached[f] = extract_all(*canonical_view(bgr, tr, ref))
            else:
                cached[f] = extract_all(*load_roi(f, m))
        rows.append(cached[f])
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    files = list(cached)
    np.savez(cache, files=np.array(files), **{k: np.stack([cached[f][k] for f in files]) for k in KEYS})
    if align_log:
        log = FEAT_DIR / "alinhamento_etapa_a.csv"
        old = pd.read_csv(log) if log.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(align_log)]).drop_duplicates("file", keep="last").to_csv(log, index=False)
    return {k: np.stack([r[k] for r in rows]) for k in KEYS}


def stack(feats: dict[str, np.ndarray], parts: list[str]) -> np.ndarray:
    return np.hstack([feats[p] for p in parts])


def fit_proba(model, X_tr, y_tr, X_ev, n_classes) -> np.ndarray:
    model.fit(X_tr, y_tr)
    proba = np.zeros((len(X_ev), n_classes))
    classes = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
    proba[:, classes] = model.predict_proba(X_ev)
    return proba


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(OUTS), default="etapa_a")
    ap.add_argument("--val-maps", nargs="+", help="usar estes mapas como validação (ignora a coluna split)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or OUTS[args.mode]

    df = pd.read_csv(LABELS)
    df = df[df["file"].map(lambda f: Path(f).exists())].reset_index(drop=True)
    is_val = df["map"].isin(args.val_maps).to_numpy() if args.val_maps else (df["split"] == "val").to_numpy()
    if not is_val.any() or is_val.all():
        raise SystemExit("precisa de imagens de treino e de validação")

    classes = sorted(df["label"].unique())
    y = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    feats = load_features(df, args.mode)
    tr, va = ~is_val, is_val
    print(f"modo {args.mode} · {len(classes)} classes · treino {tr.sum()} imagens ({df[tr]['map'].nunique()} mapas) · "
          f"validação {va.sum()} imagens ({df[va]['map'].nunique()} mapas)")

    out.mkdir(parents=True, exist_ok=True)
    results, probas = [], {}
    for fs_name, parts in FEATURE_SETS.items():
        X = stack(feats, parts)
        for m_name, model in models().items():
            proba = fit_proba(model, X[tr], y[tr], X[va], len(classes))
            probas[(fs_name, m_name)] = proba
            r = evaluate(y[va], proba, len(classes))
            results.append({"caracteristicas": fs_name, "classificador": m_name, "dim": X.shape[1], **r})
            print(f"  {fs_name:16s} {m_name:4s} dim={X.shape[1]:5d}  top1={r['top1']:.3f} top5={r['top5']:.3f} f1={r['f1']:.3f}")

    res = pd.DataFrame(results).sort_values(["top1", "top5"], ascending=False)
    res.to_csv(out / "resultados.csv", index=False, float_format="%.4f")
    yv, dv = y[va], df[va]
    reports = [tuple(res.iloc[0][["caracteristicas", "classificador"]]), ("hsv", "RF")]
    for fs_name, m_name in dict.fromkeys(reports):
        proba, tag = probas[(fs_name, m_name)], f"{fs_name}_{m_name}".replace("+", "-").lower()
        by_group(yv, proba, dv["paint_type"].to_numpy()).to_csv(out / f"por_tipo_{tag}.csv", index=False, float_format="%.4f")
        by_group(yv, proba, dv["wear"].to_numpy()).to_csv(out / f"por_desgaste_{tag}.csv", index=False, float_format="%.4f")
        by_group(yv, proba, dv["map"].to_numpy()).to_csv(out / f"por_mapa_{tag}.csv", index=False, float_format="%.4f")
        per_class(yv, proba, classes).to_csv(out / f"por_classe_{tag}.csv", index=False, float_format="%.4f")
        plot_confusion(yv, proba, classes, f"Etapa B ({args.mode}): {fs_name} + {m_name} (validação)",
                       out / f"matriz_confusao_{tag}.png")
    (out / "config.json").write_text(json.dumps({
        "modo": args.mode, "melhor": reports[0], "val_maps": sorted(dv["map"].unique()),
        "train_maps": sorted(df[tr]["map"].unique()), "n_train": int(tr.sum()), "n_val": int(va.sum())},
        indent=2, ensure_ascii=False))
    print(f"\nMelhor: {reports[0]} · resultados em {out}/")


if __name__ == "__main__":
    main()
