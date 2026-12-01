"""Etapa C: pontos de interesse (SIFT e ORB) para reordenar os candidatos da Etapa B.

Exatamente o roteiro do notebook 09.1 (aula 30/09): detectar pontos e descritores com SIFT_create/ORB_create,
casar com BFMatcher.knnMatch(k=2) e filtrar com o teste de razão de Lowe (limiar 0,8); drawMatchesKnn para a
explicação. Score de uma skin = número de bons casamentos com a melhor imagem de referência dessa skin.

Detalhes do projeto:
- Tudo é feito na pose canônica (a Etapa A desfaz escala e deslocamento) e só dentro da máscara da arma,
  sem as mãos (senão as mãos, iguais em todas as skins, dariam casamentos para todas as classes).
- Comparo a consulta com CADA imagem de referência separadamente (não com todas as da skin juntas): se
  juntasse, o 1º e o 2º vizinho seriam o mesmo ponto da arma em dois mapas, e o teste de Lowe descartaria
  justamente os casamentos bons.
- Verificação geométrica (filtro após Lowe), três variantes:
    "lowe":    só o teste de razão (09.1);
    "posicao": como a arma já está alinhada, um casamento verdadeiro liga pontos quase na mesma posição;
               descarto casamentos com deslocamento > MAX_SHIFT px. É a versão mais simples de verificação
               geométrica, possível graças ao alinhamento da Etapa A;
    "ransac":  homografia com cv2.findHomography + RANSAC, contando só os inliers. [Extra justificado: o 09.1
               cita homografia mas não calcula.]
Referências: imagens de TREINO do ChainSkins (nunca da validação ou do teste).
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.color_texture.features import canonical_view
from src.segmentation.segment import Reference

LOWE_RATIO = 0.8
MAX_SHIFT = 25.0          # px na pose canônica, resolução cheia
RANSAC_THRESH = 5.0       # px
FEAT_DIR = Path("data/features")
ALIGN_LOG = FEAT_DIR / "alinhamento_etapa_a.csv"
GEO_MODES = ("lowe", "posicao", "ransac")


def make_detector(method: str):
    if method == "sift":
        return cv2.SIFT_create(), cv2.NORM_L2
    if method == "orb":
        return cv2.ORB_create(nfeatures=1500), cv2.NORM_HAMMING
    raise ValueError(method)


@dataclass
class Features:
    xy: np.ndarray        # (N, 2) posição dos pontos na pose canônica (resolução cheia)
    desc: np.ndarray      # (N, D) descritores
    keypoints: list | None = None


def detect(bgr: np.ndarray, mask: np.ndarray, method: str = "sift") -> Features:
    det, _ = make_detector(method)
    kps, desc = det.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), mask)
    if desc is None:
        desc = np.zeros((0, 128 if method == "sift" else 32), np.float32 if method == "sift" else np.uint8)
    xy = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    return Features(xy, desc, list(kps))


def query_features(bgr: np.ndarray, transform: tuple, ref: Reference, method: str = "sift"):
    """Leva o quadro para a pose canônica (Etapa A), recorta a ROI em resolução cheia e detecta os pontos."""
    crop, mask = canonical_view(bgr, transform, ref, size=None)
    return detect(crop, mask, method), crop


def good_matches(q: Features, r: Features, norm: int) -> list:
    """knnMatch(k=2) + teste de razão de Lowe, como no 09.1. Devolve a lista de DMatch aceitos."""
    if len(q.desc) < 2 or len(r.desc) < 2:
        return []
    pairs = cv2.BFMatcher(norm).knnMatch(q.desc, r.desc, k=2)
    return [p[0] for p in pairs if len(p) == 2 and p[0].distance < LOWE_RATIO * p[1].distance]


def geo_filter(matches: list, q: Features, r: Features, mode: str) -> list:
    if mode == "lowe" or not matches:
        return matches
    a = q.xy[[m.queryIdx for m in matches]]
    b = r.xy[[m.trainIdx for m in matches]]
    if mode == "posicao":
        ok = np.hypot(*(a - b).T) <= MAX_SHIFT
        return [m for m, k in zip(matches, ok) if k]
    if mode == "ransac":
        if len(matches) < 4:
            return []
        _, inl = cv2.findHomography(a, b, cv2.RANSAC, RANSAC_THRESH)
        return [] if inl is None else [m for m, k in zip(matches, inl.ravel()) if k]
    raise ValueError(mode)


class RefDB:
    """Pontos e descritores das imagens de treino, por skin. Cacheado em data/features/keypoints_<method>.npz."""

    def __init__(self, method: str, labels: list[str], files: list[str], feats: list[Features]):
        self.method, self.labels, self.files, self.feats = method, labels, files, feats
        self.norm = make_detector(method)[1]
        self.by_class: dict[str, list[int]] = {}
        for i, lab in enumerate(labels):
            self.by_class.setdefault(lab, []).append(i)

    @classmethod
    def build(cls, method: str = "sift", labels_csv: Path = Path("data/renders/chainskins/labels.csv")) -> "RefDB":
        cache = FEAT_DIR / f"keypoints_{method}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            feats = [Features(xy, d) for xy, d in zip(z["xy"], z["desc"])]
            return cls(method, list(z["labels"]), list(z["files"]), feats)
        df = pd.read_csv(labels_csv)
        train = df[df["split"] == "train"]
        tr = pd.read_csv(ALIGN_LOG).set_index("file")
        ref = Reference.load()
        feats = []
        for f in tqdm(train["file"], desc=f"referências {method}"):
            t = tr.loc[f]
            feats.append(query_features(cv2.imread(f), (t["s"], t["dx"], t["dy"]), ref, method)[0])
        FEAT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache, labels=train["label"].to_numpy(), files=train["file"].to_numpy(),
                 xy=np.array([f.xy for f in feats], dtype=object),
                 desc=np.array([f.desc.astype(np.uint8) if method == "sift" else f.desc for f in feats], dtype=object))
        return cls.build(method, labels_csv)

    def ref_feats(self, i: int) -> Features:
        f = self.feats[i]
        return Features(f.xy, f.desc.astype(np.float32) if self.method == "sift" else f.desc)

    def score_classes(self, q: Features, classes: list[str] | None = None,
                      modes=GEO_MODES) -> dict[str, dict[str, tuple[int, int]]]:
        """Para cada skin: {modo: (nº de bons casamentos com a melhor referência, índice dessa referência)}."""
        out = {}
        for c in classes or list(self.by_class):
            best = {m: (0, -1) for m in modes}
            for i in self.by_class[c]:
                r = self.ref_feats(i)
                lowe = good_matches(q, r, self.norm)
                for m in modes:
                    n = len(geo_filter(lowe, q, r, m))
                    if n > best[m][0]:
                        best[m] = (n, i)
            out[c] = best
        return out


def draw_explanation(query_crop: np.ndarray, q: Features, db: "RefDB", ref_idx: int, mode: str = "posicao",
                     max_lines: int = 60) -> np.ndarray:
    """Artefato de explicação (drawMatchesKnn, como no 09.1): consulta x melhor referência da skin escolhida."""
    r = db.ref_feats(ref_idx)
    t = pd.read_csv(ALIGN_LOG).set_index("file").loc[db.files[ref_idx]]
    ref_crop, _ = canonical_view(cv2.imread(db.files[ref_idx]), (t["s"], t["dx"], t["dy"]), Reference.load(), size=None)
    m = geo_filter(good_matches(q, r, db.norm), q, r, mode)[:max_lines]
    kq = q.keypoints or [cv2.KeyPoint(float(x), float(y), 4) for x, y in q.xy]
    kr = [cv2.KeyPoint(float(x), float(y), 4) for x, y in r.xy]
    return cv2.drawMatchesKnn(query_crop, kq, ref_crop, kr, [[x] for x in m], None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
