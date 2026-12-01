"""Etapa D: Grad-CAM, para ver ONDE a CNN olha ao decidir (painel de explicação da caixa-preta).

Grad-CAM: pega o mapa de ativações da última camada convolucional, pondera cada canal pela média do gradiente
da classe escolhida em relação a ele e soma; o resultado (após ReLU) é um mapa de calor do que mais pesou.
[Extra justificado: não está nos notebooks, mas sem isso não há como explicar os erros da CNN; na cascata a
explicação vem de graça (máscara, histograma, casamentos SIFT).]

Duas saídas:
1. Figuras: Grad-CAM nas imagens da validação real (e em algumas da validação do ChainSkins), com a classe
   prevista e a verdadeira.
2. Número (só na entrada "recorte", validação do ChainSkins, onde há máscara exata): fração da "atenção" que cai
   na arma, nas mãos/braços e no fundo. Se a rede olha muito para o braço ou para o fundo, ela não aprendeu a
   pintura, e isso explica a queda nas imagens reais (braço de outro agente, outro cenário).

Uso:   python -m src.embedding.gradcam --run <nome do treino>   (padrão: o principal de reports/etapa_d/config.json)
Saída: reports/etapa_d/gradcam/
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.embedding.data import INDEX, RUNS, class_names, fixed_crop_mask
from src.embedding.train import pick_gpu
from src.segmentation.segment import Reference

OUT = Path("reports/etapa_d/gradcam")
# Faixa da lista de armas do HUD do CS2 (nome da skin, ex.: "AK-47 | Vulcan"), em fração da tela 16:9.
# Medida a olho nas 14 partidas do teste (30/11); cai dentro do recorte fixo, na borda direita.
HUD_FRAC = (0.89, 0.62, 1.00, 0.90)


def hud_mask() -> np.ndarray:
    m = np.zeros((1080, 1920), bool)
    x0, y0, x1, y1 = HUD_FRAC
    m[int(y0 * 1080):int(y1 * 1080), int(x0 * 1920):int(x1 * 1920)] = True
    return fixed_crop_mask(m)


def gradcam(learn, files: list[str], target: str = "pred") -> tuple[np.ndarray, np.ndarray]:
    """Mapas (n, H, W) em [0, 1] e probabilidades (n, C). target='pred' usa a classe prevista."""
    import torch
    import torch.nn.functional as F
    model = learn.model.eval()
    body = model[0]
    feats = {}
    hook = body.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    dl = learn.dls.test_dl(pd.DataFrame({"file": files}))
    cams, probs = [], []
    try:
        for (xb,) in dl:
            xb = xb.requires_grad_(False)
            out = model(xb)
            act = feats["a"]
            cls = out.argmax(1)
            grad = torch.autograd.grad(out.gather(1, cls[:, None]).sum(), act)[0]
            cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=xb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            cam = cam / cam.flatten(1).max(1).values.clamp_min(1e-8)[:, None, None]
            cams.append(cam.detach().cpu().numpy())
            probs.append(torch.softmax(out, 1).detach().cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(cams), np.concatenate(probs)


def overlay(file: str, cam: np.ndarray, title: str) -> np.ndarray:
    img = cv2.imread(file)
    img = cv2.resize(img, (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_AREA)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def grid(images: list[np.ndarray], cols: int = 3) -> np.ndarray:
    h, w = images[0].shape[:2]
    rows = [images[i:i + cols] + [np.zeros((h, w, 3), np.uint8)] * (cols - len(images[i:i + cols]))
            for i in range(0, len(images), cols)]
    return np.vstack([np.hstack(r) for r in rows])


def short(name: str) -> str:
    return name.replace("AK-47 | ", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="pasta em data/etapa_d/runs (padrão: principal, seed de menor número)")
    ap.add_argument("--n-val", type=int, default=12, help="imagens da validação ChainSkins nas figuras")
    args = ap.parse_args()

    if not args.run:
        cfg = json.loads(Path("reports/etapa_d/config.json").read_text())
        args.run = sorted(cfg["treinos_principal"])[0]
    pick_gpu()
    from fastai.vision.all import load_learner

    run_dir = RUNS / args.run
    learn = load_learner(run_dir / "model.pkl", cpu=False)
    cfg = json.loads((run_dir / "config.json").read_text())
    classes = class_names()
    idx = pd.read_csv(INDEX)
    idx = idx[idx["input"] == cfg["input"]]
    out = OUT / args.run
    out.mkdir(parents=True, exist_ok=True)

    # 1) figuras (e, nas imagens reais do recorte, a fração da atenção na faixa do HUD com o nome da skin)
    hud_rows = []
    for set_name, sel in [("val_real", (idx["set"] == "val_real") & (idx["cand"] == 0)),
                          ("test", (idx["set"] == "test") & (idx["cand"] == 0)),
                          ("val", idx["set"] == "val")]:
        rows = idx[sel]
        if set_name == "val":
            rows = rows.groupby("label").head(1).head(args.n_val)
        if rows.empty:
            continue
        cams, probs = gradcam(learn, rows["file"].tolist())
        tiles = []
        for (_, r), cam, p in zip(rows.iterrows(), cams, probs):
            pred = classes[int(p.argmax())]
            mark = "OK" if pred == r["label"] else "ERRO"
            tiles.append(overlay(r["file"], cam, f"{mark} prev: {short(pred)} ({p.max():.2f}) | real: "
                                                  f"{short(r['label'])} | {r['pose']}"))
            if cfg["input"] == "recorte" and set_name != "val":
                hud = cv2.resize(hud_mask().astype(np.uint8), (cam.shape[1], cam.shape[0]),
                                 interpolation=cv2.INTER_NEAREST) > 0
                hud_rows.append({"conjunto": set_name, "imagem": r["group"], "fonte": r["source"],
                                 "acerto": pred == r["label"], "p_max": float(p.max()),
                                 "atencao_hud": cam[hud].sum() / (cam.sum() + 1e-8), "area_hud": hud.mean()})
        cv2.imwrite(str(out / f"gradcam_{set_name}.jpg"), grid(tiles))
    if hud_rows:
        hud_df = pd.DataFrame(hud_rows)
        hud_df.to_csv(out / "atencao_hud.csv", index=False, float_format="%.4f")
        print("atenção na faixa do HUD (nome da skin):")
        print(hud_df.groupby(["conjunto", "fonte"])[["atencao_hud", "area_hud"]].mean().round(3).to_string())

    # 2) onde a atenção cai (só recorte, validação ChainSkins, com a máscara exata do viewer)
    if cfg["input"] == "recorte":
        ref = Reference.load()
        hands = fixed_crop_mask(ref.hands)
        val = idx[idx["set"] == "val"]
        cams, probs = gradcam(learn, val["file"].tolist())
        rows = []
        for (_, r), cam in zip(val.iterrows(), cams):
            vm = fixed_crop_mask(cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE) > 127)
            vm = cv2.resize(vm.astype(np.uint8), (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            hd = cv2.resize(hands.astype(np.uint8), (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            total = cam.sum() + 1e-8
            rows.append({"imagem": r["group"], "paint_type": r["paint_type"],
                         "arma": cam[vm & ~hd].sum() / total, "maos": cam[vm & hd].sum() / total,
                         "fundo": cam[~vm].sum() / total, "area_arma": (vm & ~hd).mean(),
                         "area_maos": (vm & hd).mean(), "area_fundo": (~vm).mean()})
        att = pd.DataFrame(rows)
        att.to_csv(out / "atencao_por_imagem.csv", index=False, float_format="%.4f")
        resumo = att.drop(columns="imagem").groupby("paint_type").mean()
        resumo.loc["todas"] = att.drop(columns=["imagem", "paint_type"]).mean()
        resumo.to_csv(out / "atencao_resumo.csv", float_format="%.3f")
        print(resumo.round(3).to_string())
    print(f"figuras em {out}")


if __name__ == "__main__":
    main()
