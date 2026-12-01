"""Etapa B: características de cor, forma e textura, calculadas só dentro da máscara da arma.

- Cor: histogramas HSV (notebooks 02.x, domínio do valor) com cv2.calcHist e máscara; também por zona
  (cano, meio da arma com carregador, coronha), para guardar um pouco de "onde" está cada cor.
- Forma/estrutura: HoG com os parâmetros do notebook 11.3 (9 orientações, blocos 2x2, transform_sqrt, L1).
- Textura: banco de filtros de Gabor do notebook 11.1 (4 orientações x sigma {1,3} x frequência {0.05,0.25};
  média e variância da resposta), aqui restritas aos pixels da máscara.

Duas formas de obter (recorte, máscara):
- load_roi:       ROI fixa na tela + máscara exata do ChainSkins (com braços). É o baseline de 05/11 e o
                  "teto" de segmentação; não existe numa imagem real.
- canonical_view: usa a Etapa A. Desfaz a escala e o deslocamento encontrados pelo encaixe do molde, de modo
                  que a arma fique sempre na pose canônica, e usa a máscara da arma SEM as mãos.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import feature
from skimage.filters import gabor_kernel

from src.segmentation.segment import FRAME_H, FRAME_W, Reference, affine

# Região de interesse do viewmodel em 1920x1080 (x0, y0, x1, y1). Contém o molde (x 897-1806, y 601-1080).
ROI = (880, 580, 1820, 1080)
ROI_SIZE = (240, 128)  # (largura, altura) após redimensionar; mantém a proporção 940x500
HOG_CELL = 12          # mesmo cell_size escolhido no 11.3

GABOR_KERNELS = [
    np.real(gabor_kernel(frequency, theta=theta / 4.0 * np.pi, sigma_x=sigma, sigma_y=sigma))
    for theta in range(4) for sigma in (1, 3) for frequency in (0.05, 0.25)
]


def _crop(img: np.ndarray, interp: int, size: tuple | None = ROI_SIZE) -> np.ndarray:
    """Recorta a ROI; size=None mantém a resolução cheia (940x500), usada pelo SIFT na Etapa C."""
    x0, y0, x1, y1 = ROI
    roi = img[y0:y1, x0:x1]
    return roi if size is None else cv2.resize(roi, size, interpolation=interp)


def _frame(img: np.ndarray) -> np.ndarray:
    if img.shape[:2] != (FRAME_H, FRAME_W):
        img = cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    return img


def load_roi(img_path: str, mask_path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """ROI fixa + máscara exata do ChainSkins (baseline de 05/11). Devolve (BGR, máscara 0/255)."""
    img = _frame(cv2.imread(str(img_path), cv2.IMREAD_COLOR))
    roi = _crop(img, cv2.INTER_AREA)
    if mask_path is None:
        return roi, np.full(roi.shape[:2], 255, np.uint8)
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    return roi, _crop(cv2.resize(m, (FRAME_W, FRAME_H), interpolation=cv2.INTER_NEAREST), cv2.INTER_NEAREST)


def canonical_view(bgr: np.ndarray, transform: tuple, ref: Reference,
                   size: tuple | None = ROI_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Leva o quadro para a pose canônica (desfaz s, dx, dy da Etapa A) e recorta a ROI.

    A máscara é a arma do molde (sem mãos) E a parte do quadro que existia na imagem original
    (o que saiu da tela não conta). Devolve (BGR, máscara 0/255) no mesmo formato de load_roi.
    """
    bgr = _frame(bgr)
    inv = cv2.invertAffineTransform(affine(*transform))
    canon = cv2.warpAffine(bgr, inv, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.full((FRAME_H, FRAME_W), 255, np.uint8), inv, (FRAME_W, FRAME_H),
                           flags=cv2.INTER_NEAREST, borderValue=0) > 0
    mask = (ref.template & ~ref.hands & valid).astype(np.uint8) * 255
    return _crop(canon, cv2.INTER_AREA, size), _crop(mask, cv2.INTER_NEAREST, size)


def hsv_hist(bgr: np.ndarray, mask: np.ndarray, bins=(30, 8, 16)) -> np.ndarray:
    """Histograma 2D matiz x saturação + histograma de valor (brilho), só dentro da máscara, normalizados."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], mask, [bins[0], bins[1]], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], mask, [bins[2]], [0, 256]).ravel()
    return np.concatenate([hs / max(hs.sum(), 1), v / max(v.sum(), 1)])


def hsv_zones(bgr: np.ndarray, mask: np.ndarray, n_zones: int = 3) -> np.ndarray:
    """Histograma HSV mais grosso em 3 zonas da arma, cortadas pela coordenada x dos pixels da máscara:
    cano (esquerda), meio com carregador e coronha (direita). Só faz sentido com a arma alinhada."""
    xs = np.nonzero(mask)[1]
    if len(xs) == 0:
        return np.zeros(n_zones * (12 * 4 + 8))
    cuts = np.quantile(xs, np.linspace(0, 1, n_zones + 1))
    cols = np.arange(mask.shape[1])[None, :]
    feats = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        zone = ((cols >= a) & (cols <= b) & (mask > 0)).astype(np.uint8) * 255
        feats.append(hsv_hist(bgr, zone, bins=(12, 4, 8)))
    return np.concatenate(feats)


def hog_features(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """HoG da imagem em tons de cinza com o fundo zerado (o fundo é do mapa, não da skin)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = np.where(mask > 0, gray, 0).astype(np.uint8)
    return feature.hog(gray, orientations=9, pixels_per_cell=(HOG_CELL, HOG_CELL), cells_per_block=(2, 2),
                       transform_sqrt=True, block_norm="L1")


def gabor_features(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Média e variância da resposta de cada filtro de Gabor, só nos pixels da máscara (11.1)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    inside = mask > 0
    feats = []
    for k in GABOR_KERNELS:
        filtered = ndi.convolve(gray, k, mode="wrap")[inside]
        feats += [filtered.mean(), filtered.var()] if filtered.size else [0.0, 0.0]
    return np.array(feats)


EXTRACTORS = {"hsv": hsv_hist, "hsv_zonas": hsv_zones, "hog": hog_features, "gabor": gabor_features}


def extract_all(bgr: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    return {name: fn(bgr, mask) for name, fn in EXTRACTORS.items()}
