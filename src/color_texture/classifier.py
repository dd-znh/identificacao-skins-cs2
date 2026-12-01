"""Etapa B como peça da cascata: classificador treinado e salvo, com predict_proba sobre um quadro.

Treina com todas as imagens de treino do ChainSkins no modo etapa_a (arma alinhada pela Etapa A, sem mãos),
com a combinação escolhida NA VALIDAÇÃO (reports/etapa_b/resultados.csv). Nunca escolher pelo teste.

Uso:
    python -m src.color_texture.classifier                         # treina e salva o padrão (tudo + RF)
    python -m src.color_texture.classifier --features hsv --clf RF # outro modelo (ex.: só cor)
No código:
    clf = SkinClassifier.load()                # data/models/etapa_b_tudo_rf.joblib
    seg = segment(bgr)                         # Etapa A
    proba = clf.predict_proba(bgr, seg.transform)   # vetor (20,), ordem de clf.classes
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.color_texture.baseline import FEATURE_SETS, LABELS, load_features, models, stack
from src.color_texture.features import canonical_view, extract_all
from src.segmentation.segment import Reference

MODEL_DIR = Path("data/models")


class SkinClassifier:
    def __init__(self, features: str, clf: str, model, classes: list[str]):
        self.features, self.clf, self.model, self.classes = features, clf, model, classes
        self.ref = Reference.load()

    @staticmethod
    def path(features: str = "tudo", clf: str = "RF") -> Path:
        return MODEL_DIR / f"etapa_b_{features.replace('+', '-')}_{clf.lower()}.joblib"

    @classmethod
    def train(cls, features: str = "tudo", clf: str = "RF") -> "SkinClassifier":
        df = pd.read_csv(LABELS)
        train = df[df["split"] == "train"].reset_index(drop=True)
        classes = sorted(df["label"].unique())
        y = train["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        X = stack(load_features(train, "etapa_a"), FEATURE_SETS[features])
        model = models()[clf]
        model.fit(X, y)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"features": features, "clf": clf, "model": model, "classes": classes},
                    cls.path(features, clf))
        return cls(features, clf, model, classes)

    @classmethod
    def load(cls, features: str = "tudo", clf: str = "RF") -> "SkinClassifier":
        d = joblib.load(cls.path(features, clf))
        return cls(d["features"], d["clf"], d["model"], d["classes"])

    def features_of(self, bgr: np.ndarray, transform: tuple) -> dict[str, np.ndarray]:
        return extract_all(*canonical_view(bgr, transform, self.ref))

    def predict_proba(self, bgr: np.ndarray, transform: tuple) -> np.ndarray:
        X = stack({k: v[None] for k, v in self.features_of(bgr, transform).items()}, FEATURE_SETS[self.features])
        proba = np.zeros(len(self.classes))
        cls_idx = self.model.classes_ if hasattr(self.model, "classes_") else self.model[-1].classes_
        proba[cls_idx] = self.model.predict_proba(X)[0]
        return proba

    def predict_proba_multi(self, bgr: np.ndarray, transforms: list[tuple]) -> np.ndarray:
        """Mean of predict_proba over several Stage A fits (SegResult.candidates)."""
        return np.mean([self.predict_proba(bgr, t) for t in transforms], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="tudo", choices=list(FEATURE_SETS))
    ap.add_argument("--clf", default="RF", choices=list(models()))
    args = ap.parse_args()
    c = SkinClassifier.train(args.features, args.clf)
    print(f"salvo em {SkinClassifier.path(args.features, args.clf)} · {len(c.classes)} classes")


if __name__ == "__main__":
    main()
