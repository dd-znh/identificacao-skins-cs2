"""Métricas comuns a todas as etapas (cascata clássica e CNN).

Seguem as do notebook 11.3 (acurácia, sensibilidade, especificidade, matriz de confusão) e do 12.2 (F1),
mais top-n, porque a saída do sistema é um ranking das 5 skins mais prováveis.

Todas as funções recebem:
    y_true: índices das classes verdadeiras, shape (n,)
    proba:  probabilidade (ou score) de cada classe, shape (n, n_classes); maior = mais provável
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    """Fração de amostras cuja classe verdadeira está entre as k de maior score."""
    top_k = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y in row for y, row in zip(y_true, top_k)]))


def sensitivity_specificity(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sensibilidade (recall) e especificidade por classe, um contra todos, a partir da matriz de confusão."""
    tp = np.diag(cm).astype(float)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - tp - fn - fp
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
    return sens, spec


def evaluate(y_true: np.ndarray, proba: np.ndarray, n_classes: int | None = None) -> dict:
    """Resumo com as métricas da disciplina + top-1/3/5. Médias macro (cada classe pesa igual)."""
    n_classes = n_classes or proba.shape[1]
    y_pred = proba.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    sens, spec = sensitivity_specificity(cm)
    present = cm.sum(axis=1) > 0  # classes ausentes do conjunto não entram na média
    # Especificidade fica indefinida (NaN) se o grupo só tem uma classe (sem negativos)
    spec_mean = float(np.nanmean(spec[present])) if np.isfinite(spec[present]).any() else float("nan")
    return {
        "n": int(len(y_true)),
        "top1": top_k_accuracy(y_true, proba, 1),
        "top3": top_k_accuracy(y_true, proba, 3),
        "top5": top_k_accuracy(y_true, proba, 5),
        "sensitivity": float(np.nanmean(sens[present])),
        "specificity": spec_mean,
        "f1": float(f1_score(y_true, y_pred, labels=np.flatnonzero(present), average="macro", zero_division=0)),
    }


def per_class(y_true: np.ndarray, proba: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    """Tabela por skin: sensibilidade, especificidade, top-5 e a skin com que mais se confunde."""
    y_pred = proba.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    sens, spec = sensitivity_specificity(cm)
    rows = []
    for i, name in enumerate(class_names):
        idx = y_true == i
        off = cm[i].copy()
        off[i] = 0
        rows.append({
            "classe": name, "n": int(idx.sum()), "sensibilidade": sens[i], "especificidade": spec[i],
            "top5": top_k_accuracy(y_true[idx], proba[idx], 5) if idx.any() else np.nan,
            "mais_confundida_com": class_names[off.argmax()] if off.sum() else "",
            "n_confusoes": int(off.max()),
        })
    return pd.DataFrame(rows)


def by_group(y_true: np.ndarray, proba: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Métricas separadas por grupo (ex.: paint_type, wear, mapa)."""
    n_classes = proba.shape[1]
    rows = [{"grupo": g, **evaluate(y_true[groups == g], proba[groups == g], n_classes)}
            for g in sorted(set(groups))]
    return pd.DataFrame(rows)


def plot_confusion(y_true: np.ndarray, proba: np.ndarray, class_names: list[str], title: str, path) -> None:
    """Salva a matriz de confusão (linhas = verdadeira, colunas = prevista), normalizada por linha."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, proba.argmax(axis=1), labels=range(len(class_names)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    short = [n.split("|")[-1].strip() for n in class_names]
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(short)), short, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    for i in range(len(short)):
        for j in range(len(short)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("prevista")
    ax.set_ylabel("verdadeira")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
