# Комплект для съёмки своих фото (тест): PDF накладных в натуральную величину + план кадров в gold.csv.
# python gen_labels.py --n 24 --start 900000 --out data/labels_own   # накладные не пересекаются с обучением
# python own_kit.py            # → data/real/own/labels_print.pdf, data/real/own/gold.csv (план, 192 кадра)
# python own_kit.py --rename   # фото из телефона (в порядке съёмки) → имена по плану 001.jpg…
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).parent / "data"
LAB, OWN = DATA / "labels_own", DATA / "real" / "own"
DPI, BOXES = 300, 24
mm = lambda v: round(v * DPI / 25.4)
TYPES = ["dent", "tear", "wet", "opened"]  # коробка i → TYPES[i % 4]: любой префикс плана сбалансирован
HOW = {
    "dent": ["вмятина 3–5 см на углу или ребре", "вмятина 6–9 см + потёртости", "смята грань, вмятина 10–15 см"],
    "tear": ["надрез 3–5 см", "дыра Ø5–9 см, края вдавлены", "дыра Ø12–20 см"],
    "wet": ["1 пятно воды на 1 грани", "2–3 пятна на 1–2 гранях", "3–5 пятен на 2–3 гранях, задеть накладную"],
    "opened": ["переклеить скотчем другого цвета", "скотч сорван, клапаны чуть приоткрыты", "скотч снят, клапаны распахнуты"],
}
LIGHT = ["окно днём", "потолочная лампа", "настольная лампа сбоку", "полумрак", "вспышка"]
BG = ["пол", "стол", "ковёр", "подъезд/улица", "полка"]


def plan():
    rows, n = [], 0
    for b in range(BOXES):
        t, wid = TYPES[b % 4], f"{900000 + b:06d}"
        env = f"свет: {LIGHT[b % 5]}; фон: {BG[(b // 5 + b) % 5]}"
        for sev in range(4):
            cls, how = ("intact", "целая") if sev == 0 else (t, HOW[t][sev - 1])
            for shot in ("общий план, видна повреждённая сторона и накладная", "крупно: накладная и место повреждения"):
                n += 1
                rows.append({"file": f"{n:03d}.jpg", "class": cls, "severity": sev, "waybill_id": wid,
                             "comment": f"коробка {b + 1:02d}; {how}; {shot}; {env}"})
    return rows


def pdf():
    W, H, M, G = mm(210), mm(297), mm(8), mm(7)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", mm(3))
    labs = [json.loads(jp.read_text(encoding="utf-8")) for jp in sorted(LAB.glob("9*.json"))[:BOXES]]
    pages = []  # [страница, низ последней накладной]; ширина 100–150 мм → по одной в ряд, раскладка по высоте
    for m in sorted(labs, key=lambda m: -m["size_mm"][1]):
        w, h = mm(m["size_mm"][0]), mm(m["size_mm"][1])
        pg = next((p for p in pages if p[1] + G + h <= H - M), None)
        if pg is None:
            pg = [Image.new("RGB", (W, H), "white"), M]
            pages.append(pg)
        x, y = M, pg[1] + G
        pg[0].paste(Image.open(LAB / m["image"]).convert("RGB").resize((w, h), Image.LANCZOS), (x, y))
        d = ImageDraw.Draw(pg[0])
        d.rectangle([x - 1, y - 1, x + w, y + h], outline=(150, 150, 150))
        d.text((x, y - mm(4.5)), f"№ {m['id']} — коробка {int(m['id']) - 900000 + 1:02d}", fill="black", font=font)
        pg[1] = y + h
    out = OWN / "labels_print.pdf"
    pages[0][0].save(out, save_all=True, append_images=[p[0] for p in pages[1:]], resolution=DPI)
    print(f"{out}: {len(pages)} стр. A4, печатать в масштабе 100 %")


def rename():
    with open(OWN / "gold.csv", encoding="utf-8-sig", newline="") as f:
        want = [r["file"] for r in csv.DictReader(f)]
    photos = sorted(p for p in OWN.iterdir() if p.suffix.lower() in (".jpg", ".jpeg") and p.name not in want)
    if len(photos) != len(want):
        raise SystemExit(f"фото {len(photos)}, строк в плане {len(want)}: лишние удалить или вычеркнуть строки из gold.csv")
    for p, n in zip(photos, want):
        p.rename(OWN / n)
    print(f"переименовано {len(photos)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rename", action="store_true")
    ap.add_argument("--force", action="store_true", help="перезаписать gold.csv")
    a = ap.parse_args()
    if a.rename:
        return rename()
    pdf()
    g = OWN / "gold.csv"
    if g.exists() and "пример" not in g.read_text(encoding="utf-8-sig") and not a.force:
        raise SystemExit(f"{g} уже заполнен — не трогаю (--force перезапишет)")
    rows = plan()
    with open(g, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{g}: {len(rows)} кадров, {BOXES} коробок")


if __name__ == "__main__":
    main()
