"""Etapa A: segmentação da arma num quadro de jogo (1920x1080, viewmodel destro).

Ideia: a forma do viewmodel (arma + braços) é sempre a mesma; o que muda com FOV e viewmodel_offset é a
posição e o tamanho. Então, em vez de procurar a arma "do zero", encaixo um MOLDE (a silhueta de referência,
calculada no treino por src/segmentation/reference.py) na imagem, e a região das mãos vai junto com o molde.

Passos e de onde vem cada técnica:
1. Bordas: filtro bilateral + Canny (aula 02/09, notebooks 04.x).
2. Encaixe do molde por casamento de chanfro (chamfer matching): transformada de distância das bordas
   (morfologia, aula 26/08) e busca do deslocamento + escala em que o contorno do molde cai mais perto das
   bordas da imagem. É uma medida de distância entre formas (aula 09/09). A busca é grossa e depois fina.
   [Extra justificado: o chanfro não aparece nos notebooks; é a forma mais simples de comparar um contorno
   com um mapa de bordas.]
3. (Opcional, refine=True) Ajuste fino da silhueta com superpixels de Felzenszwalb (aula 23/09): fico com
   os superpixels majoritariamente dentro do molde encaixado. Na validação do ChainSkins PIOROU a IoU
   (0,97 -> 0,93; ver relatório), porque lá a forma é exata e os superpixels só vazam para o fundo.
   Fica desligado por padrão; reavaliar no teste real, onde a perspectiva pode diferir do molde.
4. Arma = silhueta E NÃO mãos (molde das mãos transformado junto); limpeza com fechamento e componentes
   conexos (aulas 26/08 e 30/09).
5. visible_frac = área da arma encontrada / área esperada da arma na escala encontrada. < 0,30 => recusar.
   Limitação: só com o molde, isso mede a parte da arma que saiu da tela, não oclusão por outro objeto.

Convenção da transformação: escala s em torno do centro da tela (é como o FOV age) + deslocamento (dx, dy):
    p' = s * (p - c) + c + (dx, dy),  c = (960, 540).
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from skimage.segmentation import felzenszwalb

REF_DIR = Path("configs/segmentation")
FRAME_H, FRAME_W = 1080, 1920
CENTER = (FRAME_W / 2, FRAME_H / 2)
HALF = 0.5                       # o encaixe e os superpixels rodam em meia resolução (960x540)
SCALES = np.round(np.arange(0.80, 1.2001, 0.02), 3)
SHIFT_RANGE = 100                # px (resolução cheia) em x e em y
TAU = 10.0                       # truncamento da distância no chanfro (px em meia resolução)
MIN_INSIDE = 0.6                 # fração mínima de pontos do contorno dentro da tela
REFUSE_BELOW = 0.30              # recusar se menos de 30% da arma estiver visível
N_CANDIDATES = 5                 # distinct low-chamfer fits kept for Stage B to average over (chosen on val_real)
CAND_MIN_SHIFT = 24              # px (full resolution); two fits closer than this and CAND_MIN_DSCALE are the same
CAND_MIN_DSCALE = 0.06


def affine(s: float, dx: float, dy: float) -> np.ndarray:
    cx, cy = CENTER
    return np.array([[s, 0, (1 - s) * cx + dx], [0, s, (1 - s) * cy + dy]], np.float32)


def warp_mask(mask: np.ndarray, s: float, dx: float, dy: float) -> np.ndarray:
    out = cv2.warpAffine(mask.astype(np.uint8) * 255, affine(s, dx, dy), (FRAME_W, FRAME_H),
                         flags=cv2.INTER_NEAREST, borderValue=0)
    return out > 127


def warp_image(img: np.ndarray, s: float, dx: float, dy: float) -> np.ndarray:
    return cv2.warpAffine(img, affine(s, dx, dy), (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


@dataclass
class Reference:
    template: np.ndarray           # bool, arma + braços, posição canônica
    hands: np.ndarray              # bool, só as mãos/braços
    weapon_area: int
    contour: np.ndarray = field(repr=False)  # (N, 2) pontos do contorno do molde, resolução cheia

    @classmethod
    def load(cls, ref_dir: Path = REF_DIR) -> "Reference":
        t = cv2.imread(str(ref_dir / "molde_viewmodel.png"), cv2.IMREAD_GRAYSCALE) > 127
        h = cv2.imread(str(ref_dir / "maos.png"), cv2.IMREAD_GRAYSCALE) > 127
        cnts, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = np.concatenate([c[:, 0, :] for c in cnts]).astype(np.float32)
        # a borda da tela não é borda da arma: descarto os pontos colados nela
        on_border = (pts[:, 0] <= 2) | (pts[:, 0] >= FRAME_W - 3) | (pts[:, 1] <= 2) | (pts[:, 1] >= FRAME_H - 3)
        pts = pts[~on_border][::4]
        return cls(template=t, hands=h, weapon_area=int((t & ~h).sum()), contour=pts)


@dataclass
class SegResult:
    weapon: np.ndarray             # bool, máscara da arma (sem mãos), resolução cheia
    viewmodel: np.ndarray          # bool, arma + braços
    hands: np.ndarray              # bool, mãos (molde transformado)
    transform: tuple               # (s, dx, dy)
    chamfer: float                 # distância média do contorno às bordas (px meia resolução); menor = melhor
    visible_frac: float
    refused: bool
    edges: np.ndarray = field(repr=False)
    candidates: list = field(default_factory=list, repr=False)  # [(transform, chamfer)], best first


def edge_map(bgr: np.ndarray) -> np.ndarray:
    """Bordas em meia resolução: bilateral (suaviza sem borrar contornos) + Canny."""
    small = cv2.resize(bgr, None, fx=HALF, fy=HALF, interpolation=cv2.INTER_AREA)
    smooth = cv2.bilateralFilter(small, 9, 75, 75)
    return cv2.Canny(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), 50, 150)


def _chamfer_scores(dist: np.ndarray, pts: np.ndarray, s: float, dxs: np.ndarray, dys: np.ndarray) -> np.ndarray:
    """Para uma escala s, devolve a grade (len(dys), len(dxs)) de distâncias médias de chanfro."""
    cx, cy = CENTER
    base = (pts - (cx, cy)) * s + (cx, cy)                     # resolução cheia, sem deslocamento
    h, w = dist.shape
    X = (base[None, None, :, 0] + dxs[None, :, None]) * HALF   # (1, nx, N)
    Y = (base[None, None, :, 1] + dys[:, None, None]) * HALF   # (ny, 1, N)
    X = np.broadcast_to(X, (len(dys), len(dxs), len(pts)))
    Y = np.broadcast_to(Y, (len(dys), len(dxs), len(pts)))
    xi, yi = np.rint(X).astype(np.int32), np.rint(Y).astype(np.int32)
    inside = (xi >= 1) & (xi < w - 1) & (yi >= 1) & (yi < h - 1)
    d = np.where(inside, np.minimum(dist[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)], TAU), 0.0)
    n_in = inside.sum(-1)
    score = d.sum(-1) / np.maximum(n_in, 1)
    return np.where(n_in >= MIN_INSIDE * len(pts), score, np.inf)


def align(edges: np.ndarray, ref: Reference) -> tuple[tuple[float, float, float], float]:
    """Busca (s, dx, dy) que minimiza o chanfro. Grossa (4 px, 0,02) e depois fina (1 px, 0,005)."""
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    best = (np.inf, 1.0, 0.0, 0.0)
    coarse = np.arange(-SHIFT_RANGE, SHIFT_RANGE + 1, 4, dtype=np.float32)
    for s in SCALES:
        g = _chamfer_scores(dist, ref.contour, s, coarse, coarse)
        i = np.unravel_index(np.argmin(g), g.shape)
        if g[i] < best[0]:
            best = (float(g[i]), float(s), float(coarse[i[1]]), float(coarse[i[0]]))
    _, s0, dx0, dy0 = best
    fine = np.arange(-4, 5, 1, dtype=np.float32)
    for s in np.round(np.arange(s0 - 0.02, s0 + 0.0201, 0.005), 4):
        g = _chamfer_scores(dist, ref.contour, s, dx0 + fine, dy0 + fine)
        i = np.unravel_index(np.argmin(g), g.shape)
        if g[i] < best[0]:
            best = (float(g[i]), float(s), float(dx0 + fine[i[1]]), float(dy0 + fine[i[0]]))
    return best[1:], best[0]


def align_candidates(edges: np.ndarray, ref: Reference, k: int = N_CANDIDATES) -> list[tuple[tuple, float]]:
    """The k lowest-chamfer transforms on the coarse grid that are mutually distinct.

    On real gameplay the chamfer curve is almost flat (the ChainSkins template is not the exact in-game
    outline), so the single best fit is often wrong while a near-best one is right. Stage B averages its
    prediction over these k fits instead of trusting one (see the report).
    """
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    coarse = np.arange(-SHIFT_RANGE, SHIFT_RANGE + 1, 4, dtype=np.float32)
    pool = []
    for s in SCALES:
        g = _chamfer_scores(dist, ref.contour, s, coarse, coarse)
        for iy, ix in zip(*np.unravel_index(np.argsort(g, axis=None)[:200], g.shape)):
            pool.append((float(g[iy, ix]), float(s), float(coarse[ix]), float(coarse[iy])))
    pool.sort()
    keep = []
    for c in pool:
        if all(abs(c[1] - o[1]) >= CAND_MIN_DSCALE or max(abs(c[2] - o[2]), abs(c[3] - o[3])) >= CAND_MIN_SHIFT
               for o in keep):
            keep.append(c)
        if len(keep) == k:
            break
    return [(c[1:], c[0]) for c in keep]


def refine_with_superpixels(bgr: np.ndarray, prior: np.ndarray, min_overlap: float = 0.5) -> np.ndarray:
    """Fica com os superpixels de Felzenszwalb que estão majoritariamente dentro do molde encaixado."""
    ys, xs = np.nonzero(prior)
    if len(xs) == 0:
        return prior
    m = 40
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m, FRAME_W)
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m, FRAME_H)
    crop = cv2.resize(bgr[y0:y1, x0:x1], None, fx=HALF, fy=HALF, interpolation=cv2.INTER_AREA)
    pcrop = cv2.resize(prior[y0:y1, x0:x1].astype(np.uint8), crop.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    seg = felzenszwalb(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), scale=200, sigma=0.8, min_size=60)
    inside = np.bincount(seg.ravel(), weights=pcrop.ravel(), minlength=seg.max() + 1)
    total = np.bincount(seg.ravel(), minlength=seg.max() + 1)
    keep = (inside / np.maximum(total, 1)) >= min_overlap
    small = keep[seg].astype(np.uint8)
    out = np.zeros((FRAME_H, FRAME_W), bool)
    out[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
    return out


def clean(mask: np.ndarray, min_area: int = 3000) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(lab, keep)


def segment(bgr: np.ndarray, ref: Reference | None = None, refine: bool = False,
            n_candidates: int = 1) -> SegResult:
    """Segmenta a arma num quadro BGR (qualquer tamanho; é redimensionado para 1920x1080).

    With n_candidates > 1, also returns the n best distinct fits in candidates (see align_candidates);
    the first one is replaced by the refined best fit.
    """
    ref = ref or Reference.load()
    if bgr.shape[:2] != (FRAME_H, FRAME_W):
        bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    edges = edge_map(bgr)
    (s, dx, dy), score = align(edges, ref)
    viewmodel = warp_mask(ref.template, s, dx, dy)
    hands = warp_mask(ref.hands, s, dx, dy)
    if refine:
        viewmodel = clean(refine_with_superpixels(bgr, viewmodel))
    weapon = clean(viewmodel & ~hands)
    visible = float(weapon.sum() / (ref.weapon_area * s * s))
    candidates = [((s, dx, dy), score)]
    if n_candidates > 1:
        candidates += align_candidates(edges, ref, n_candidates)[1:]
    return SegResult(weapon=weapon, viewmodel=viewmodel, hands=hands, transform=(s, dx, dy), chamfer=score,
                     visible_frac=visible, refused=visible < REFUSE_BELOW, edges=edges, candidates=candidates)


def overlay(bgr: np.ndarray, r: SegResult) -> np.ndarray:
    """Artefato de explicação: arma em vermelho, mãos em azul, contorno do molde encaixado em amarelo."""
    if bgr.shape[:2] != (FRAME_H, FRAME_W):
        bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    v = bgr.copy()
    v[r.weapon] = (0.5 * v[r.weapon] + (0, 0, 127)).astype(np.uint8)
    v[r.hands] = (0.5 * v[r.hands] + (127, 0, 0)).astype(np.uint8)
    cnts, _ = cv2.findContours(r.viewmodel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(v, cnts, -1, (0, 255, 255), 2)
    s, dx, dy = r.transform
    txt = f"s={s:.3f} dx={dx:+.0f} dy={dy:+.0f} visivel={r.visible_frac:.0%}" + (" RECUSA" if r.refused else "")
    cv2.putText(v, txt, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
    return v
