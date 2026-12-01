"""Gera prints em primeira pessoa (viewmodel) das skins com o ChainSkins 3D Viewer.

O viewer (https://github.com/ChainSkins/cs2-3d-viewer) roda os shaders do CS2 em WebGL e tem
uma API de embed: carregamos o embed num iframe, mandamos mensagens (`postMessage`) para trocar
skin, mapa e float, e pedimos a print (`cs3d:screenshot`, PNG).

Uso:
    python -m src.synthetic.chainskins_render                          # config padrão
    python -m src.synthetic.chainskins_render --limit-skins 2 --limit-maps 2   # teste rápido

Saída: data/renders/chainskins/<split>/<skin_slug>/<mapa>__f<float>__s<seed>.jpg   (imagem com fundo)
       data/renders/chainskins/<split>/<skin_slug>/<mapa>__f<float>__s<seed>__mask.png (máscara arma+braços)
       data/renders/chainskins/labels.csv
É retomável: imagens que já existem são puladas.

Ressalvas (vão para o relatório):
- Não é o renderizador do jogo: segundo o autor, a luz do mapa não atinge a arma como no jogo.
- O fundo do mapa é um vídeo pré-renderizado da tela de inspeção, não uma partida.
- Marca d'água "chainskins.net" no canto superior esquerdo (fora da ROI da arma).
- Os assets vêm da CDN do ChainSkins: uma requisição por vez, com pausas, e tudo cacheado.
"""
import argparse
import base64
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

EMBED_ORIGIN = "https://3d.chainskins.net"

HOST_HTML = """<!doctype html><html><body style="margin:0;background:#000">
<iframe id="v" src="{src}" style="border:0;width:{w}px;height:{h}px" allow="fullscreen"></iframe>
<script>
  const frame = document.getElementById('v');
  window.__msgs = [];
  window.addEventListener('message', (e) => {{
    if (e.source !== frame.contentWindow) return;
    // Screenshots (PNG base64, megabytes each) stay out of the list: otherwise every poll
    // would copy all previous ones to Python and the batch would slow down quadratically.
    if (e.data && e.data.type === 'cs3d:screenshot') {{
      window.__lastShot = e.data.dataUrl;
      window.__msgs.push({{type: e.data.type, id: e.data.id}});
      return;
    }}
    window.__msgs.push(e.data);
  }});
  window.send = (m) => frame.contentWindow.postMessage(m, '{origin}');
</script></body></html>"""


def wear_name(f: float) -> str:
    if f < 0.07: return "Factory New"
    if f < 0.15: return "Minimal Wear"
    if f < 0.38: return "Field-Tested"
    if f < 0.45: return "Well-Worn"
    return "Battle-Scarred"


class Viewer:
    """Controla o embed por postMessage dentro de uma página hospedeira."""

    def __init__(self, page, timeout_s: float):
        self.page = page
        self.timeout_s = timeout_s

    def _wait_for(self, types: set[str], since: int) -> dict:
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            msgs = self.page.evaluate("s => window.__msgs.slice(s)", since)
            for m in msgs:
                if isinstance(m, dict) and m.get("type") in types:
                    return m
            time.sleep(0.2)
        raise TimeoutError(f"embed não respondeu {types} em {self.timeout_s}s")

    def _n(self) -> int:
        return self.page.evaluate("window.__msgs.length")

    def wait_ready(self) -> None:
        self._wait_for({"cs3d:ready"}, 0)

    def load(self, def_index: int, paint: str, options: dict) -> dict:
        n = self._n()
        self.page.evaluate("m => window.send(m)", {
            "type": "cs3d:load", "target": {"def": int(def_index), "paint": int(paint)}, "options": options,
        })
        msg = self._wait_for({"cs3d:loaded", "cs3d:error"}, n)
        if msg["type"] == "cs3d:error":
            raise RuntimeError(msg.get("message"))
        return msg["item"]

    def set(self, options: dict) -> None:
        self.page.evaluate("m => window.send(m)", {"type": "cs3d:set", "options": options})

    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        """Retorna (imagem composta BGR, máscara do viewmodel 0/255).

        - Composta: captura da tela do iframe (fundo do mapa, que é um <video>, + canvas 3D).
        - Máscara: o `cs3d:screenshot` da API devolve só o canvas 3D, em PNG com alfa; o alfa
          marca arma + braços/luvas. Alfa baixo (sombras suaves) é descartado com limiar 128.
        """
        composite_png = self.page.locator("#v").screenshot()
        composite = cv2.imdecode(np.frombuffer(composite_png, np.uint8), cv2.IMREAD_COLOR)

        n = self._n()
        self.page.evaluate("m => window.send(m)", {"type": "cs3d:screenshot", "id": f"shot{n}"})
        self._wait_for({"cs3d:screenshot"}, n)
        data_url = self.page.evaluate("() => { const d = window.__lastShot; window.__lastShot = null; return d; }")
        rgba = cv2.imdecode(np.frombuffer(base64.b64decode(data_url.split(",", 1)[1]), np.uint8),
                            cv2.IMREAD_UNCHANGED)
        if rgba.ndim != 3 or rgba.shape[2] != 4:
            return composite, None
        mask = (rgba[..., 3] > 128).astype(np.uint8) * 255
        h, w = mask.shape
        mask[: int(0.10 * h), : int(0.17 * w)] = 0  # marca d'água "chainskins.net" (vai até ~15% x 8% da tela)
        return composite, mask


def looks_valid(img: np.ndarray, mask: np.ndarray | None) -> bool:
    """Descarta frames vazios (tela preta/carregando) ou sem viewmodel visível na máscara."""
    if img is None or float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std()) < 10.0:
        return False
    return mask is not None and mask.mean() / 255 > 0.02


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/render_chainskins.json"))
    parser.add_argument("--limit-skins", type=int, help="só as N primeiras skins (teste)")
    parser.add_argument("--limit-maps", type=int, help="só os N primeiros mapas de cada split (teste)")
    parser.add_argument("--headed", action="store_true", help="mostrar a janela do navegador")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    skins = json.loads(Path(cfg["manifest"]).read_text())[: args.limit_skins]
    splits = {"train": cfg["maps_train"][: args.limit_maps], "val": cfg["maps_val"][: args.limit_maps]}
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "labels.csv"
    w, h = cfg["viewport"]
    wait = cfg["wait"]

    new_file = not labels_path.exists()
    labels_f = labels_path.open("a", newline="")
    writer = csv.writer(labels_f)
    if new_file:
        writer.writerow(["file", "mask", "label", "paint_index", "paint_type", "split", "map", "float", "wear", "seed"])

    with sync_playwright() as p:
        # Chrome do sistema: usa a GPU de verdade (WebGL mais rápido e fiel que o software render)
        browser = p.chromium.launch(channel="chrome", headless=not args.headed,
                                    args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": w, "height": h})
        src = f"{EMBED_ORIGIN}/embed?view=fpv&viewmodel_sway=0&ui=0"
        # O embed só aceita ser emoldurado por páginas http(s) (frame-ancestors *), não about:blank:
        # servimos a página hospedeira numa URL local falsa interceptada pelo Playwright.
        host_url = "http://host.local/"
        html = HOST_HTML.format(src=src, w=w, h=h, origin=EMBED_ORIGIN)
        page.route(host_url, lambda route: route.fulfill(status=200, content_type="text/html", body=html))
        page.goto(host_url)
        viewer = Viewer(page, wait["load_timeout_s"])
        viewer.wait_ready()

        done = skipped = failed = 0
        for split, maps in splits.items():
            for map_id in maps:
                for skin in skins:
                    slug = Path(skin["image"]).stem
                    todo = [(f, s) for f in cfg["floats"] for s in cfg["seeds"]
                            if not (out_dir / split / slug / f"{map_id}__f{f:.2f}__s{s}.jpg").exists()]
                    skipped += len(cfg["floats"]) * len(cfg["seeds"]) - len(todo)
                    if not todo:
                        continue
                    try:
                        item = viewer.load(cfg["weapon_def"], skin["paint_index"], {
                            "view": "fpv", "map": map_id, "float": todo[0][0], "seed": todo[0][1],
                            "viewmodel_sway": False,
                        })
                    except Exception as e:  # registra e segue: uma skin falhar não para o lote
                        print(f"  ERRO ao carregar {skin['label']} em {map_id}: {e}")
                        failed += len(todo)
                        continue
                    time.sleep(wait["after_load_s"])
                    for i, (f, s) in enumerate(todo):
                        f_real = min(max(f, item["floatMin"]), item["floatMax"])
                        if i > 0:
                            viewer.set({"float": f_real, "seed": s})
                            time.sleep(wait["after_set_s"])
                        img, mask = viewer.capture()
                        if not looks_valid(img, mask):
                            time.sleep(wait["after_load_s"])
                            img, mask = viewer.capture()
                        if not looks_valid(img, mask):
                            print(f"  frame inválido: {skin['label']} {map_id} f={f}")
                            failed += 1
                            continue
                        dest = out_dir / split / slug / f"{map_id}__f{f:.2f}__s{s}.jpg"
                        mask_dest = dest.with_name(dest.stem + "__mask.png")
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]])
                        cv2.imwrite(str(mask_dest), mask)
                        writer.writerow([str(dest), str(mask_dest), skin["label"], skin["paint_index"],
                                         skin["paint_type"], split, map_id, f"{f_real:.4f}", wear_name(f_real), s])
                        labels_f.flush()
                        done += 1
                    print(f"[{split}] {map_id:18s} {skin['label']:28s} ok")
                    time.sleep(wait["between_skins_s"])
        browser.close()
    labels_f.close()
    print(f"\nGeradas: {done} · já existiam: {skipped} · falhas: {failed} · rótulos em {labels_path}")


if __name__ == "__main__":
    main()
