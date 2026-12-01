"""Baixa o catálogo de skins (ByMykel/CSGO-API) e as imagens de referência de um subconjunto.

Uso:
    python -m src.catalog.fetch                      # só o catálogo
    python -m src.catalog.fetch --config configs/prototype_ak47.json   # catálogo + imagens do protótipo

Tudo é cacheado em data/catalog/: nada é baixado de novo se o arquivo já existir.
Observação: a API não tem mais pt-BR (só en e zh-CN, verificado em 04/11/2026).
"""
import argparse
import json
import ssl
import time
import urllib.request
from pathlib import Path

try:  # o Python do python.org no macOS não traz certificados; certifi resolve
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()

CATALOG_URL = "https://raw.githubusercontent.com/ByMykel/CSGO-API/main/public/api/en/skins.json"
CATALOG_DIR = Path("data/catalog")
CATALOG_FILE = CATALOG_DIR / "skins.json"
IMAGES_DIR = CATALOG_DIR / "images"
REQUEST_DELAY_S = 0.5  # pausa entre downloads de imagem (respeitar a CDN da Steam)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ufsc-visao-cs2-skins/0.1"})
    with urllib.request.urlopen(req, timeout=60, context=SSL_CONTEXT) as resp:
        dest.write_bytes(resp.read())


def load_catalog(force: bool = False) -> list[dict]:
    """Retorna a lista de skins, baixando o JSON só se ainda não estiver em cache."""
    if force or not CATALOG_FILE.exists():
        print(f"Baixando catálogo de {CATALOG_URL}")
        download(CATALOG_URL, CATALOG_FILE)
    return json.loads(CATALOG_FILE.read_text())


def slugify(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_").replace("__", "_")


def fetch_subset(catalog: list[dict], config_path: Path) -> Path:
    """Baixa as imagens das skins do config e grava um manifest.json com os metadados."""
    config = json.loads(config_path.read_text())
    by_name = {s["name"]: s for s in catalog}

    missing = [s["name"] for s in config["skins"] if s["name"] not in by_name]
    if missing:
        raise SystemExit(f"Skins não encontradas no catálogo: {missing}")

    manifest = []
    for entry in config["skins"]:
        skin = by_name[entry["name"]]
        img_path = IMAGES_DIR / f"{slugify(skin['name'])}.png"
        if not img_path.exists():
            print(f"  baixando {skin['name']}")
            download(skin["image"], img_path)
            time.sleep(REQUEST_DELAY_S)
        manifest.append({
            "label": skin["name"],
            "id": skin["id"],
            "weapon": skin["weapon"]["name"],
            "pattern": skin["pattern"]["name"],
            "paint_index": skin["paint_index"],
            "rarity": skin["rarity"]["name"],
            "min_float": skin["min_float"],
            "max_float": skin["max_float"],
            "paint_type": entry.get("paint_type"),
            "hard_pair": entry.get("hard_pair"),
            "image": str(img_path),
        })

    out = CATALOG_DIR / f"manifest_{config_path.stem}.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON com a lista de skins do subconjunto")
    parser.add_argument("--force", action="store_true", help="baixar o catálogo de novo")
    args = parser.parse_args()

    catalog = load_catalog(force=args.force)
    print(f"Catálogo: {len(catalog)} skins")
    if args.config:
        out = fetch_subset(catalog, args.config)
        print(f"Manifest gravado em {out}")


if __name__ == "__main__":
    main()
