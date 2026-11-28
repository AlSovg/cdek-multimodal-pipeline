"""Скачивает CC0-ассеты Poly Haven (HDRI 1k + текстуры пола 1k) в assets/ и пишет assets/ASSETS.md.

python fetch_assets.py   (~40 МБ)
"""
import json
import urllib.request
from pathlib import Path

HDRIS = ["empty_warehouse_01", "abandoned_garage", "garage", "parking_garage", "skylit_garage", "hangar_interior",
         "small_hangar_01", "machine_shop_02", "unfinished_office", "empty_workshop", "phone_shop", "urban_street_01",
         "overcast_industrial_courtyard", "brown_photostudio_02"]
FLOORS = ["concrete_floor_02", "garage_floor", "hangar_concrete_floor", "laminate_floor_02", "dirty_concrete",
          "asphalt_02", "linoleum_brown", "dark_wooden_planks", "herringbone_parquet", "large_grey_tiles"]
OUT = Path(__file__).parent / "assets"


def get(url, dst):
    if not dst.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "stips-prototype/1.0"})
        dst.write_bytes(urllib.request.urlopen(req, timeout=60).read())


def files(asset):
    req = urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers={"User-Agent": "stips-prototype"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def main():
    rows = []
    (OUT / "hdri").mkdir(parents=True, exist_ok=True)
    (OUT / "floor").mkdir(parents=True, exist_ok=True)
    for h in HDRIS:
        url = files(h)["hdri"]["1k"]["hdr"]["url"]
        get(url, OUT / "hdri" / f"{h}.hdr")
        rows.append(("HDRI", h, url))
    for t in FLOORS:
        f = files(t)
        for key, suffix in (("Diffuse", "diff"), ("nor_gl", "nor")):
            url = f[key]["1k"]["jpg"]["url"]
            get(url, OUT / "floor" / f"{t}_{suffix}.jpg")
        rows.append(("текстура пола", t, f["Diffuse"]["1k"]["jpg"]["url"]))
    lines = ["# Внешние ассеты", "",
             "Все ассеты — Poly Haven (https://polyhaven.com), лицензия **CC0 1.0** (public domain, "
             "https://polyhaven.com/license). Атрибуция не требуется, указываем для прозрачности.", "",
             "Шрифты — системные шрифты Windows (`C:/Windows/Fonts`), в датасет не копируются, "
             "используются только для растеризации текста.", "",
             "| Тип | Ассет | URL |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    (OUT / "ASSETS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"assets: {len(HDRIS)} HDRI, {len(FLOORS)} floors -> {OUT}")


if __name__ == "__main__":
    main()
