"""Etapa D: aumento de dados (data augmentation) do fast.ai, em quatro níveis para o estudo de ablação.

O treino só tem renders do ChainSkins: uma pose, um braço e a luz do viewer. As imagens reais diferem em
pontos que já medimos, e cada nível cobre uma parte dessa diferença:
- nenhuma: só redimensiona. Linha de base: mostra a CNN "decorando" a pose fixa, como o HoG.
- geo:     escala 0,8-1,3 com centro aleatório (arma maior e deslocada no jogo: FOV, viewmodel_offset),
           rotação de até 5° e leve distorção de perspectiva. SEM espelhamento: o espelho vira viewmodel
           canhoto, que mostra o outro lado da arma (fora do escopo).
- geo_cor: geo + brilho, contraste e saturação (no jogo a pintura sai mais escura e dessaturada).
           SEM mudar o matiz: o matiz é justamente o que separa Red de Blue Laminate.
- forte:   geo_cor + compressão JPEG e desfoque (vídeo) + apagamento aleatório de retângulos (adesivos,
           HUD, legendas).
As transformações são as do fast.ai (aug_transforms, Saturation, RandomErasing), vistas no notebook 12.2;
JpegBlur é a única escrita aqui, porque o fast.ai não tem compressão JPEG.
"""
import io
import random

from PIL import ImageFilter
from fastai.vision.all import (PadMode, PILImage, RandomErasing, RandTransform, Resize, ResizeMethod,
                               Saturation, aug_transforms)

AUG_LEVELS = ("nenhuma", "geo", "geo_cor", "forte")


class JpegBlur(RandTransform):
    """Desfoque gaussiano e recompressão JPEG aleatórios, só no treino (split_idx=0)."""
    order = 2  # depois de Resize (1), antes de ToTensor (5): trabalha na imagem PIL

    def __init__(self, p: float = 0.75, quality: tuple = (15, 75), p_blur: float = 0.3,
                 radius: tuple = (0.5, 1.5)):
        super().__init__(p=p)
        self.quality, self.p_blur, self.radius = quality, p_blur, radius

    def before_call(self, b, split_idx):
        super().before_call(b, split_idx)
        self.q = random.randint(*self.quality)
        self.blur = random.random() < self.p_blur
        self.r = random.uniform(*self.radius)

    def encodes(self, x: PILImage):
        img = x.filter(ImageFilter.GaussianBlur(self.r)) if self.blur else x
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.q)
        return PILImage.create(buf.getvalue())


def item_tfms(level: str, size: tuple) -> list:
    tfms = [Resize(size, method=ResizeMethod.Squish)]
    if level == "forte":
        tfms.append(JpegBlur())
    return tfms


def batch_tfms(level: str, size: tuple) -> list:
    assert level in AUG_LEVELS, level
    if level == "nenhuma":
        return []
    color = level in ("geo_cor", "forte")
    tfms = aug_transforms(size=size, do_flip=False, max_rotate=5.0, min_zoom=0.8, max_zoom=1.3, max_warp=0.1,
                          p_affine=0.9, max_lighting=0.5 if color else 0.0, p_lighting=0.9,
                          pad_mode=PadMode.Zeros)
    if color:
        tfms.append(Saturation(max_lighting=0.5, p=0.75))
    if level == "forte":
        tfms.append(RandomErasing(p=0.5, sh=0.15, max_count=3))
    return tfms
