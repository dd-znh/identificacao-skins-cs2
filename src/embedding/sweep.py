"""Etapa D: roda um estágio da grade de configs/etapa_d.json (cada configuração x cada seed), pulando os
treinos que já terminaram (preds.csv existe). Cada treino é um processo src.embedding.train separado, que
escolhe a GPU mais livre; --parallel N roda N treinos ao mesmo tempo (o servidor é compartilhado: N pequeno).

Uso:   python -m src.embedding.sweep --stage aug --parallel 3
       python -m src.embedding.sweep --stage arch --set aug=geo_cor   # aplica a escolha feita no estágio aug
       python -m src.embedding.sweep --stage aug --dry-run            # só lista o que rodaria
Log de cada treino: data/etapa_d/runs/<nome>/train.log
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src.embedding.data import INPUT_SIZE, RUNS
from src.embedding.train import run_name

CONFIG = Path("configs/etapa_d.json")


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def jobs(stage: str, overrides: dict, seeds: list[int] | None) -> list[tuple[str, list[str]]]:
    cfg = json.loads(CONFIG.read_text())
    out = []
    for item in cfg["stages"][stage]:
        c = {**cfg["defaults"], **item, **overrides}
        size = tuple(c.get("size") or INPUT_SIZE[c["input"]])
        for seed in seeds or cfg["seeds"]:
            name = run_name(c["input"], c["arch"], c["aug"], size, c["epochs_frozen"], c["epochs"], seed)
            cmd = [sys.executable, "-m", "src.embedding.train", "--input", c["input"], "--arch", c["arch"],
                   "--aug", c["aug"], "--seed", str(seed), "--epochs-frozen", str(c["epochs_frozen"]),
                   "--epochs", str(c["epochs"]), "--bs", str(c["bs"]), "--size", str(size[0]), str(size[1])]
            if c.get("monitor"):
                cmd += ["--monitor", c["monitor"]]
            out.append((name, cmd))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="CHAVE=VALOR",
                    help="sobrescreve um campo de todas as configurações do estágio (ex.: aug=geo_cor)")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    overrides = {k: _value(v) for k, v in (s.split("=", 1) for s in args.set)}
    todo = [(n, c) for n, c in jobs(args.stage, overrides, args.seeds) if not (RUNS / n / "preds.csv").exists()]
    print(f"estágio {args.stage}: {len(todo)} treinos a rodar")
    for n, _ in todo:
        print("  ", n)
    if args.dry_run:
        return

    running, failed, t0 = [], [], time.time()
    while todo or running:
        while todo and len(running) < args.parallel:
            name, cmd = todo.pop(0)
            (RUNS / name).mkdir(parents=True, exist_ok=True)
            log = open(RUNS / name / "train.log", "w")
            running.append((name, subprocess.Popen(cmd + ["--name", name], stdout=log, stderr=subprocess.STDOUT),
                            log))
            print(f"[{time.time() - t0:6.0f} s] começou {name}", flush=True)
            time.sleep(20)  # dá tempo de o treino ocupar a GPU antes de o próximo escolher a sua
        for item in list(running):
            name, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                status = "ok" if proc.returncode == 0 else f"FALHOU ({proc.returncode}), ver train.log"
                if proc.returncode:
                    failed.append(name)
                print(f"[{time.time() - t0:6.0f} s] terminou {name}: {status}", flush=True)
        time.sleep(5)
    print(f"fim em {time.time() - t0:.0f} s; falhas: {failed or 'nenhuma'}")


if __name__ == "__main__":
    main()
