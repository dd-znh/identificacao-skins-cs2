"""Etapa D: repassa imagens NOVAS pelos modelos já treinados, sem treinar de novo.

Quando entram imagens novas (teste real em data/test_real/<fonte>/ ou mais validação em data/val_real/<fonte>/),
o fluxo é:
    python -m src.embedding.prepare --jobs 32     # gera os recortes das imagens novas e atualiza o índice
    python -m src.embedding.predict               # este script
    python -m src.embedding.report                # tabelas atualizadas
Para cada treino em data/etapa_d/runs/, carrega o model.pkl e calcula as probabilidades só das linhas do índice
que ainda não estão no preds.csv dele (as previsões antigas ficam como estavam, então nada do que já foi
reportado muda). Os baselines DINOv2 não têm modelo salvo: são recalculados inteiros (~15 s cada).

Uso:   python -m src.embedding.predict [--runs <nome> ...] [--force]
       --force recalcula todas as previsões, não só as que faltam.
"""
import argparse
import json
import subprocess
import sys

import pandas as pd

from src.embedding.data import INDEX, RUNS, class_names
from src.embedding.train import pick_gpu


def pending(index: pd.DataFrame, cfg: dict, preds_path, force: bool) -> pd.DataFrame:
    evals = index[(index["input"] == cfg["input"]) & (index["set"] != "train")]
    if force or not preds_path.exists():
        return evals
    done = set(pd.read_csv(preds_path, usecols=["file"])["file"])
    return evals[~evals["file"].isin(done)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", help="só estes treinos (padrão: todos)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    pick_gpu()
    import torch
    from fastai.vision.all import load_learner

    classes = class_names()
    index = pd.read_csv(INDEX)
    run_dirs = [RUNS / n for n in args.runs] if args.runs else sorted(p for p in RUNS.iterdir() if p.is_dir())
    dinov2, n_done = set(), 0
    for run_dir in run_dirs:
        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            print(f"pulado (sem config.json): {run_dir.name}")
            continue
        cfg = json.loads(cfg_path.read_text())
        preds_path = run_dir / "preds.csv"
        todo = pending(index, cfg, preds_path, args.force)
        if todo.empty:
            continue
        if cfg["arch"].startswith("dinov2"):
            dinov2.add((cfg["arch"].removeprefix("dinov2_"), cfg["input"]))
            continue
        if not (run_dir / "model.pkl").exists():
            print(f"AVISO: {run_dir.name} não tem model.pkl ({len(todo)} imagens sem previsão)")
            continue

        learn = load_learner(run_dir / "model.pkl", cpu=not torch.cuda.is_available())
        assert list(learn.dls.vocab) == classes, f"{run_dir.name}: classes em outra ordem"
        probs, _ = learn.get_preds(dl=learn.dls.test_dl(todo))
        new = pd.DataFrame(probs.numpy(), columns=classes)
        new.insert(0, "file", todo["file"].values)
        new.insert(1, "set", todo["set"].values)
        if preds_path.exists() and not args.force:
            old = pd.read_csv(preds_path)
            new = pd.concat([old[~old["file"].isin(new["file"])], new], ignore_index=True)
        new.to_csv(preds_path, index=False, float_format="%.5f")
        print(f"{run_dir.name}: +{len(todo)} previsões ({', '.join(sorted(todo['set'].unique()))})", flush=True)
        n_done += 1
        del learn
        torch.cuda.empty_cache()

    for model, inp in sorted(dinov2):
        subprocess.run([sys.executable, "-m", "src.embedding.dinov2_knn", "--model", model, "--input", inp],
                       check=True)
    print(f"fim: {n_done} treinos atualizados, {len(dinov2)} DINOv2 recalculados")


if __name__ == "__main__":
    main()
