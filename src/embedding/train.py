"""Etapa D: treina uma CNN com fast.ai seguindo o roteiro do notebook 12.2 e salva as previsões em todos os
conjuntos de avaliação (val, pert, val_real, test), para o report.py comparar com a cascata.

Roteiro (12.2, com o vocabulário do LAPIX):
1. vision_learner com backbone pré-treinado no ImageNet (ResNet do torchvision; EfficientNet do timm, 12.3),
   CrossEntropyLossFlat;
2. lr_find -> fit_one_cycle com o backbone congelado (TRANSFER LEARNING: só a cabeça nova treina);
3. unfreeze -> novo lr_find -> fit_one_cycle com taxas discriminativas (FINE-TUNING da rede toda);
4. SaveModelCallback guarda a melhor época de cada fase.

Monitor do SaveModelCallback: o 12.2 usa F1, mas na validação do ChainSkins o F1 chega a 1,0 em poucas épocas
(pose fixa, como o HoG) e o callback ficaria com a PRIMEIRA época que empata em 1,0, quase sem fine-tuning.
Por isso o padrão aqui é valid_loss, que continua informativo depois que o F1 satura (--monitor f1_score
reproduz o 12.2).

Uso:   python -m src.embedding.train --input recorte --arch resnet34 --aug forte --seed 0
Saída: data/etapa_d/runs/<nome>/ (preds.csv, history.csv, config.json, lr_find_*.png, model.pkl)
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from src.embedding.data import INDEX, INPUT_SIZE, INPUTS, RUNS, class_names
from src.eval.metrics import evaluate

ARCHS = ("resnet18", "resnet34", "resnet50", "efficientnet_b0", "efficientnet_b2")
TRAIN_SETS = ("train", "val")


def run_name(input: str, arch: str, aug: str, size: tuple, epochs_frozen: int, epochs: int, seed: int) -> str:
    return f"{input}__{arch}__{aug}__{size[0]}x{size[1]}__e{epochs_frozen}-{epochs}__s{seed}"


def pick_gpu() -> None:
    """Servidor compartilhado: usa a GPU com mais memória livre, se ninguém fixou CUDA_VISIBLE_DEVICES."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return
    free = [tuple(int(v) for v in line.split(",")) for line in out.strip().splitlines()]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(max(free, key=lambda t: t[1])[0])


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="recorte", choices=list(INPUTS))
    ap.add_argument("--arch", default="resnet34", choices=list(ARCHS))
    ap.add_argument("--aug", default="forte", choices=["nenhuma", "geo", "geo_cor", "forte"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs-frozen", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), help="padrão: tamanho do recorte salvo")
    ap.add_argument("--monitor", default="valid_loss", choices=["valid_loss", "f1_score"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", help="nome da pasta do treino (padrão: gerado pelos parâmetros)")
    ap.add_argument("--no-export", action="store_true", help="não salvar model.pkl (economiza disco)")
    return ap.parse_args(argv)


def _history(learn, phase: str) -> list[dict]:
    names = learn.recorder.metric_names[1:-1]  # tira 'epoch' e 'time'
    return [{"fase": phase, "epoca": i, **dict(zip(names, map(float, v)))}
            for i, v in enumerate(learn.recorder.values)]


def _save_lr_plot(path: Path) -> None:
    import matplotlib.pyplot as plt
    plt.gcf().savefig(path, dpi=100, bbox_inches="tight")
    plt.close("all")


def main(argv=None) -> None:
    args = parse_args(argv)
    size = tuple(args.size) if args.size else INPUT_SIZE[args.input]
    name = args.name or run_name(args.input, args.arch, args.aug, size, args.epochs_frozen, args.epochs, args.seed)
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)

    pick_gpu()
    import matplotlib
    matplotlib.use("Agg")
    import torch
    from fastai.vision.all import (CategoryBlock, ColReader, ColSplitter, CrossEntropyLossFlat, DataBlock, F1Score,
                                   ImageBlock, SaveModelCallback, accuracy, resnet18, resnet34, resnet50, set_seed,
                                   top_k_accuracy, valley, vision_learner)
    from src.embedding.augment import batch_tfms, item_tfms

    set_seed(args.seed, reproducible=True)
    classes = class_names()
    index = pd.read_csv(INDEX)
    index = index[index["input"] == args.input]
    data = index[index["set"].isin(TRAIN_SETS)].copy()
    data["is_valid"] = data["set"] == "val"

    dblock = DataBlock(blocks=(ImageBlock, CategoryBlock(vocab=classes)), get_x=ColReader("file"),
                       get_y=ColReader("label"), splitter=ColSplitter("is_valid"),
                       item_tfms=item_tfms(args.aug, size), batch_tfms=batch_tfms(args.aug, size))
    dls = dblock.dataloaders(data, bs=args.bs, num_workers=args.workers)
    assert list(dls.vocab) == classes
    dls.show_batch(max_n=9, figsize=(12, 7))
    _save_lr_plot(run_dir / "amostra_treino.png")

    arch = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}.get(args.arch, args.arch)
    learn = vision_learner(dls, arch, loss_func=CrossEntropyLossFlat(),
                           metrics=[accuracy, top_k_accuracy, F1Score(average="macro")],
                           path=run_dir, model_dir=".")
    t0 = time.time()

    # 1) transfer learning: backbone congelado, só a cabeça nova treina
    lr1 = float(learn.lr_find(suggest_funcs=(valley,)).valley)
    _save_lr_plot(run_dir / "lr_find_1_congelado.png")
    learn.fit_one_cycle(args.epochs_frozen, lr1, cbs=SaveModelCallback(monitor=args.monitor, fname="fase1"))
    history = _history(learn, "congelado")

    # 2) fine-tuning: rede toda, taxas menores nas primeiras camadas
    learn.unfreeze()
    lr2 = float(learn.lr_find(suggest_funcs=(valley,)).valley)
    _save_lr_plot(run_dir / "lr_find_2_descongelado.png")
    learn.fit_one_cycle(args.epochs, slice(lr2 / 10, lr2), cbs=SaveModelCallback(monitor=args.monitor, fname="fase2"))
    history += _history(learn, "descongelado")
    train_time = time.time() - t0
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False, float_format="%.5f")

    # previsões em todos os conjuntos que não são treino
    evals = index[~index["set"].isin(["train"])].reset_index(drop=True)
    probs, _ = learn.get_preds(dl=learn.dls.test_dl(evals))
    preds = pd.DataFrame(probs.numpy(), columns=classes)
    preds.insert(0, "file", evals["file"].values)
    preds.insert(1, "set", evals["set"].values)
    preds.to_csv(run_dir / "preds.csv", index=False, float_format="%.5f")

    if not args.no_export:
        learn.export("model.pkl")
    for f in run_dir.glob("fase*.pth"):
        f.unlink()

    summary = {}
    y_all = evals["label"].map(classes.index).to_numpy()
    P = probs.numpy()
    for set_name in ("val", "val_real", "test"):
        sel = ((evals["set"] == set_name) & (evals["cand"] == 0)).to_numpy()
        if sel.any():
            summary[set_name] = evaluate(y_all[sel], P[sel], len(classes))
    cfg = {**{k: v for k, v in vars(args).items() if k != "name"}, "name": name, "size": list(size),
           "lr_congelado": lr1, "lr_descongelado": lr2, "tempo_treino_s": round(train_time, 1),
           "n_treino": int((~data["is_valid"]).sum()), "n_val": int(data["is_valid"].sum()),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "torch": torch.__version__, "resumo": summary}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(json.dumps({"nome": name, "tempo_s": round(train_time), **{k: {m: round(v, 3) for m, v in d.items()}
                                                                     for k, d in summary.items()}}, indent=1))


if __name__ == "__main__":
    main()
