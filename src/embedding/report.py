"""Etapa D: junta todos os treinos (data/etapa_d/runs/*) em tabelas, com média e desvio entre seeds, e compara
a melhor configuração com a cascata, nas mesmas imagens e com as mesmas métricas (src/eval/metrics.py).

Conjuntos avaliados por treino:
- val (ChainSkins, 300): satura perto de 1,0, como na cascata; serve de sanidade, não de escolha;
- pert: as 8 perturbações do protocolo fixo (mesmas da Etapa A/B/C);
- val_real: todas, escopo (pose de repouso) e fora do escopo (inspeção/tiro). Na entrada "canonico" há duas
  variantes: só o melhor encaixe da Etapa A e a média das previsões nos 5 melhores encaixes (como a cascata);
- test, quando existir.
A configuração principal é escolhida na VALIDAÇÃO REAL (top-1 médio em todas, depois top-5), nunca no teste.

Uso:   python -m src.embedding.report [--principal <chave>]
Saída: reports/etapa_d/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.embedding.data import INDEX, RUNS, class_names
from src.eval.metrics import by_group, evaluate, per_class, plot_confusion
from src.segmentation.evaluate import PERTURBATIONS

OUT = Path("reports/etapa_d")
CASCADE_REAL = Path("reports/val_real/k5/predicoes.csv")
# cascata no teste: python -m src.eval.real data/test_real/<fonte> ... --out reports/test_real
CASCADE_TEST = Path("reports/test_real/predicoes.csv")
CASCADE_PERT = Path("reports/etapa_c/robustez_top1.csv")
CASCADE_NAME = "B tudo_RF + C (sift, posicao)"
IN_SCOPE = "repouso"
# Limiar de recusa da CNN, fixado em 25/11 na validação real ANTES de existir o teste. 
# Não mudar depois de ver o teste.
REFUSE_THRESHOLD = 0.5
METRICS = ["top1", "top3", "top5", "sensitivity", "specificity", "f1"]


def config_key(cfg: dict) -> str:
    h, w = cfg["size"]
    return f"{cfg['input']} | {cfg['arch']} | {cfg['aug']} | {h}x{w} | e{cfg['epochs_frozen']}+{cfg['epochs']}"


def load_runs() -> list[tuple[dict, pd.DataFrame]]:
    runs = []
    for p in sorted(RUNS.glob("*/preds.csv")):
        cfg_path = p.parent / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            cfg["key"] = config_key(cfg)
            runs.append((cfg, pd.read_csv(p)))
    return runs


def real_subsets(rows: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    pose = rows["pose"].fillna(IN_SCOPE).to_numpy()
    subsets = [("todas", np.ones(len(rows), bool)), ("escopo", pose == IN_SCOPE), ("fora", pose != IN_SCOPE)]
    sources = rows["source"].fillna("").to_numpy()
    if len(set(sources)) > 1:  # várias pastas (YouTube, jogo, ...): resultado também separado por fonte
        subsets += [(f"fonte: {s}", sources == s) for s in sorted(set(sources))]
    return subsets


def real_probas(cfg: dict, idx: pd.DataFrame, P: pd.DataFrame, set_name: str, classes: list[str]):
    """Linhas (uma por imagem) e probabilidades por variante: melhor encaixe e, no canônico, média de 5."""
    sub = idx[idx["set"] == set_name]
    if sub.empty:
        return None, {}
    first = sub[sub["cand"] == 0].reset_index(drop=True)
    variants = {"": P.loc[first["file"], classes].to_numpy()}
    if cfg["input"] == "canonico" and (sub["cand"] > 0).any():
        mean = P.loc[sub["file"], classes].groupby(sub["group"].values).mean()
        variants = {" (melhor encaixe)": variants[""], " (média de 5 encaixes)": mean.loc[first["group"]].to_numpy()}
    return first, variants


def evaluate_run(cfg: dict, preds: pd.DataFrame, idx: pd.DataFrame, classes: list[str]) -> list[dict]:
    idx = idx[idx["input"] == cfg["input"]]
    P = preds.set_index("file")
    y_of = lambda rows: rows["label"].map(classes.index).to_numpy()
    base = {"chave": cfg["key"], "seed": cfg["seed"], "treino": cfg["name"]}
    rows = []
    val = idx[idx["set"] == "val"]
    rows.append({**base, "conjunto": "val", "subconjunto": "todas", "variante": "",
                 **evaluate(y_of(val), P.loc[val["file"], classes].to_numpy(), len(classes))})
    pert = idx[idx["set"] == "pert"]
    for name, *_ in PERTURBATIONS:
        sub = pert[pert["perturbation"] == name]
        if len(sub):
            rows.append({**base, "conjunto": "pert", "subconjunto": name, "variante": "",
                         **evaluate(y_of(sub), P.loc[sub["file"], classes].to_numpy(), len(classes))})
    for set_name in ("val_real", "test"):
        first, variants = real_probas(cfg, idx, P, set_name, classes)
        if first is None:
            continue
        for vname, proba in variants.items():
            for sname, sel in real_subsets(first):
                if sel.any():
                    rows.append({**base, "conjunto": set_name, "subconjunto": sname, "variante": vname.strip(" ()"),
                                 **evaluate(y_of(first)[sel], proba[sel], len(classes))})
    return rows


def cascade_rows() -> list[dict]:
    """Números da cascata nos mesmos conjuntos, a partir dos relatórios das Etapas B/C e de src/eval/real.py."""
    rows = []
    for conjunto, path in [("val_real", CASCADE_REAL), ("test", CASCADE_TEST)]:
        if not path.exists():
            continue
        pred = pd.read_csv(path)
        pose = pred["pose"].fillna(IN_SCOPE)
        for sistema, col in [("cascata: B média de 5 encaixes", "pos_b_k"), ("cascata: A + B + C (1 encaixe)",
                                                                              "pos_cascata")]:
            for sname, sel in [("todas", pose.notna()), ("escopo", pose == IN_SCOPE), ("fora", pose != IN_SCOPE)]:
                pos = pred.loc[sel, col]
                if len(pos):
                    rows.append({"sistema": sistema, "conjunto": conjunto, "subconjunto": sname, "n": len(pos),
                                 "top1": (pos <= 1).mean(), "top3": (pos <= 3).mean(), "top5": (pos <= 5).mean()})
    if CASCADE_PERT.exists():
        piv = pd.read_csv(CASCADE_PERT).set_index("sistema")
        if CASCADE_NAME in piv.index:
            for name, v in piv.loc[CASCADE_NAME].items():
                rows.append({"sistema": f"cascata: {CASCADE_NAME}", "conjunto": "pert", "subconjunto": name,
                             "n": 300, "top1": v})
    return rows


def mean_std(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, dropna=False)
    out = g[METRICS].mean().add_suffix("_media").join(g[["top1", "top5"]].std().add_suffix("_dp"))
    out["n_seeds"] = g["seed"].nunique()
    out["n_imagens"] = g["n"].first()
    return out.reset_index()


def choose_principal(summary: pd.DataFrame) -> str:
    real = summary[(summary["conjunto"] == "val_real") & (summary["subconjunto"] == "todas")]
    real = real[~real["chave"].str.contains("dinov2")]
    if real.empty:
        raise SystemExit("nenhum treino com val_real; rode o prepare e os treinos antes")
    real = real.sort_values(["top1_media", "top5_media"], ascending=False)
    return real.iloc[0]["chave"]


def refusal_table(firsts: list[pd.DataFrame], probas: list[np.ndarray], classes: list[str]) -> pd.DataFrame:
    """Recusa por confiança (p_max < limiar): cobertura e acurácia nas respondidas, juntando as seeds."""
    rows_all = pd.concat(firsts, ignore_index=True)
    P = np.concatenate(probas)
    y = rows_all["label"].map(classes.index).to_numpy()
    p_max, hit = P.max(1), P.argmax(1) == y
    out_scope = rows_all["pose"].fillna(IN_SCOPE).to_numpy() != IN_SCOPE
    rows = []
    for t in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        ans = p_max >= t
        rows.append({"limiar": t, "cobertura": ans.mean(), "acerto_nas_respondidas": hit[ans].mean() if ans.any()
                     else np.nan, "recusa_dentro_escopo": (~ans[~out_scope]).mean(),
                     "recusa_fora_escopo": (~ans[out_scope]).mean() if out_scope.any() else np.nan})
    return pd.DataFrame(rows)


def plot_history(run_dir: Path, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.read_csv(run_dir / "history.csv")
    h["passo"] = range(len(h))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for col in ("train_loss", "valid_loss"):
        ax[0].plot(h["passo"], h[col], marker="o", label=col)
    ax[1].plot(h["passo"], h["f1_score"], marker="o", color="tab:green", label="F1 (val ChainSkins)")
    n_frozen = (h["fase"] == "congelado").sum()
    for a in ax:
        a.axvline(n_frozen - 0.5, color="gray", ls="--", lw=1)
        a.set_xlabel("época (congelado | descongelado)")
        a.legend()
    ax[0].set_ylabel("perda")
    fig.suptitle(run_dir.name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--principal", help="chave da configuração principal (padrão: melhor top-1 em val_real)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    classes = class_names()
    idx = pd.read_csv(INDEX)
    runs = load_runs()
    print(f"{len(runs)} treinos encontrados")
    long = pd.DataFrame([r for cfg, preds in runs for r in evaluate_run(cfg, preds, idx, classes)])
    long.to_csv(OUT / "resultados_por_treino.csv", index=False, float_format="%.4f")
    summary = mean_std(long, ["chave", "conjunto", "subconjunto", "variante"])
    summary.to_csv(OUT / "resumo.csv", index=False, float_format="%.4f")

    # tabela principal: uma linha por configuração
    def pick(conj, sub, col, var=None):
        s = summary[(summary["conjunto"] == conj) & (summary["subconjunto"] == sub)]
        if var is not None:
            s = s[s["variante"].isin(["", var])]
        return s.drop_duplicates("chave", keep="last").set_index("chave")[col]
    main_table = pd.DataFrame({
        "n_seeds": pick("val", "todas", "n_seeds"),
        "val_cs_top1": pick("val", "todas", "top1_media"),
        "pert_pior_top1": summary[summary["conjunto"] == "pert"].groupby("chave")["top1_media"].min(),
        "jpeg30_top1": pick("pert", "JPEG 30", "top1_media"),
        "real_todas_top1": pick("val_real", "todas", "top1_media", "média de 5 encaixes"),
        "real_todas_top1_dp": pick("val_real", "todas", "top1_dp", "média de 5 encaixes"),
        "real_todas_top5": pick("val_real", "todas", "top5_media", "média de 5 encaixes"),
        "real_escopo_top1": pick("val_real", "escopo", "top1_media", "média de 5 encaixes"),
        "real_fora_top1": pick("val_real", "fora", "top1_media", "média de 5 encaixes"),
    }).sort_values(["real_todas_top1", "real_todas_top5"], ascending=False)
    main_table.to_csv(OUT / "tabela_configuracoes.csv", float_format="%.3f")

    order = [p[0] for p in PERTURBATIONS]
    rob = summary[summary["conjunto"] == "pert"].pivot_table(index="chave", columns="subconjunto",
                                                            values="top1_media")
    rob[[c for c in order if c in rob.columns]].to_csv(OUT / "robustez_top1.csv", float_format="%.3f")

    principal = args.principal or choose_principal(summary)
    print(f"configuração principal (escolhida na validação real): {principal}")
    p_runs = [(cfg, preds) for cfg, preds in runs if cfg["key"] == principal]

    # comparação com a cascata e com o DINOv2
    comp = cascade_rows()
    for label, keysel in [("CNN principal: " + principal, summary["chave"] == principal),
                          *[(f"DINOv2 + 1-NN: {k}", summary["chave"] == k)
                            for k in summary.loc[summary["chave"].str.contains("dinov2"), "chave"].unique()]]:
        for _, r in summary[keysel].iterrows():
            if r["conjunto"] in ("val_real", "test") and r["variante"] not in ("", "média de 5 encaixes"):
                continue
            comp.append({"sistema": label, "conjunto": r["conjunto"], "subconjunto": r["subconjunto"],
                         "n": r["n_imagens"], "top1": r["top1_media"], "top3": r["top3_media"],
                         "top5": r["top5_media"], "top1_dp": r["top1_dp"]})
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "comparacao_cascata.csv", index=False, float_format="%.3f")

    # detalhes da principal: matriz de confusão (val, seed de menor número), por tipo/desgaste, imagens reais
    cfg0, preds0 = min(p_runs, key=lambda t: t[0]["seed"])
    sub_idx = idx[idx["input"] == cfg0["input"]]
    P0 = preds0.set_index("file")
    val = sub_idx[sub_idx["set"] == "val"]
    y_val, p_val = val["label"].map(classes.index).to_numpy(), P0.loc[val["file"], classes].to_numpy()
    plot_confusion(y_val, p_val, classes, f"CNN principal, validação ChainSkins\n{principal}",
                   OUT / "matriz_confusao_val.png")
    per_class(y_val, p_val, classes).to_csv(OUT / "por_classe_val.csv", index=False, float_format="%.3f")
    by_group(y_val, p_val, val["paint_type"].to_numpy()).to_csv(OUT / "por_tipo_val.csv", index=False,
                                                                 float_format="%.3f")
    by_group(y_val, p_val, val["wear"].to_numpy()).to_csv(OUT / "por_desgaste_val.csv", index=False,
                                                           float_format="%.3f")
    plot_history(RUNS / cfg0["name"], OUT / "curvas_treino.png")

    refusal_summary = []
    for set_name, suffix in [("val_real", ""), ("test", "_teste")]:
        firsts, probas, per_image = [], [], []
        for cfg, preds in p_runs:
            first, variants = real_probas(cfg, sub_idx, preds.set_index("file"), set_name, classes)
            if first is None:
                continue
            proba = variants.get(" (média de 5 encaixes)", variants.get(""))
            firsts.append(first)
            probas.append(proba)
            for i, r in first.iterrows():
                order_c = np.argsort(-proba[i])
                per_image.append({"seed": cfg["seed"], "imagem": r["group"], "fonte": r["source"],
                                  "rotulo": r["label"], "pose": r["pose"],
                                  "posicao": int(np.where(order_c == classes.index(r["label"]))[0][0]) + 1,
                                  "p_max": round(float(proba[i].max()), 3),
                                  "top3": " / ".join(classes[j].replace("AK-47 | ", "") for j in order_c[:3])})
        if not per_image:
            continue
        name = "val_real_por_imagem.csv" if set_name == "val_real" else "teste_por_imagem.csv"
        pd.DataFrame(per_image).to_csv(OUT / name, index=False)
        ref = refusal_table(firsts, probas, classes)
        ref.to_csv(OUT / f"recusa_por_confianca{suffix}.csv", index=False, float_format="%.3f")
        refusal_summary.append({"conjunto": set_name, **ref[ref["limiar"] == REFUSE_THRESHOLD].iloc[0].to_dict()})
    (OUT / "config.json").write_text(json.dumps({"principal": principal, "n_treinos": len(runs),
                                                 "treinos_principal": [c["name"] for c, _ in p_runs]},
                                                indent=2, ensure_ascii=False))

    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(main_table.round(3).to_string())
        print()
        print(comp.pivot_table(index="sistema", columns=["conjunto", "subconjunto"], values="top1").round(3)
              .to_string())
        if refusal_summary:
            print(f"\nrecusa da CNN principal com o limiar fixado (p_max < {REFUSE_THRESHOLD}):")
            print(pd.DataFrame(refusal_summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
