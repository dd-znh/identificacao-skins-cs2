"""Etapa D, baseline sem treino: embeddings do DINOv2 (aula 11/11, Visual Transformers) + vizinho mais próximo.

Nenhum peso é ajustado. Cada recorte vira um vetor (o token CLS do ViT pré-treinado de forma auto-supervisionada
pela Meta), normalizado; a nota de uma skin é a maior similaridade de cosseno entre a consulta e as imagens de
TREINO daquela skin (1-NN por classe, a mesma ideia da "melhor referência" da Etapa C). Compara um modelo
genérico, que nunca viu CS2, com a CNN ajustada às 20 skins.
[Extra opcional; os pesos vêm do timm (Hugging Face Hub).]

Uso:   python -m src.embedding.dinov2_knn --model vits14 --input recorte
Saída: data/etapa_d/runs/dinov2_<modelo>__<entrada>/ (preds.csv e config.json no mesmo formato do train.py)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src.embedding.data import INDEX, INPUTS, RUNS, class_names
from src.embedding.train import pick_gpu

MODELS = {"vits14": "vit_small_patch14_dinov2.lvd142m", "vitb14": "vit_base_patch14_dinov2.lvd142m"}
SIZE = {"recorte": (252, 448), "canonico": (238, 448)}  # múltiplos de 14 (tamanho do patch), mesma proporção
TEMPERATURE = 0.02  # só transforma similaridade em "probabilidade" para as métricas; não muda o ranking


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vits14", choices=list(MODELS))
    ap.add_argument("--input", default="recorte", choices=list(INPUTS))
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    pick_gpu()
    import timm
    import torch
    import torch.nn.functional as F
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(MODELS[args.model], pretrained=True, num_classes=0, dynamic_img_size=True)
    model = model.eval().to(device)
    h, w = SIZE[args.input]
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(files: list[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(files), args.bs):
            batch = [np.asarray(Image.open(f).convert("RGB").resize((w, h), Image.BILINEAR)) for f in files[i:i + args.bs]]
            x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255.0
            out.append(F.normalize(model((x - mean) / std), dim=1))
        return torch.cat(out)

    t0 = time.time()
    classes = class_names()
    index = pd.read_csv(INDEX)
    index = index[index["input"] == args.input]
    train = index[index["set"] == "train"]
    evals = index[index["set"] != "train"].reset_index(drop=True)
    ref = embed(train["file"].tolist())
    ref_y = torch.tensor(train["label"].map(classes.index).to_numpy(), device=device)
    q = embed(evals["file"].tolist())
    sim = q @ ref.T                                          # (n_consultas, n_referências)
    score = torch.stack([sim[:, ref_y == c].max(dim=1).values for c in range(len(classes))], dim=1)
    probs = torch.softmax(score / TEMPERATURE, dim=1).cpu().numpy()

    name = f"dinov2_{args.model}__{args.input}"
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame(probs, columns=classes)
    preds.insert(0, "file", evals["file"].values)
    preds.insert(1, "set", evals["set"].values)
    preds.to_csv(run_dir / "preds.csv", index=False, float_format="%.5f")
    cfg = {"name": name, "input": args.input, "arch": f"dinov2_{args.model}", "aug": "sem_treino", "seed": 0,
           "size": [h, w], "epochs_frozen": 0, "epochs": 0, "timm_model": MODELS[args.model],
           "tempo_s": round(time.time() - t0, 1)}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(f"{name}: {len(evals)} consultas em {cfg['tempo_s']} s -> {run_dir}")


if __name__ == "__main__":
    main()
