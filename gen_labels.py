"""2D-генератор курьерских накладных/этикеток (все ПДн фейковые, бренд — заглушка).

python gen_labels.py --n 100 --out data/labels --seed 0
На каждую этикетку: NNNNNN.png (чистая, текстура для 3D), NNNNNN_aug.png (мятая/шумная, 2D-датасет для T1),
NNNNNN.json (gt-поля + метаданные вёрстки).
"""
import argparse
import datetime as dt
import json
import random
from pathlib import Path

import cv2
import numpy as np
import qrcode
from barcode.charsets.code128 import CODES, STOP
from faker import Faker
from PIL import Image, ImageDraw, ImageFont

FONTS = "C:/Windows/Fonts/"
# (обычный, жирный) — все с кириллицей
FONT_SETS = [("arial.ttf", "arialbd.ttf"), ("ARIALN.TTF", "ARIALNB.TTF"), ("calibri.ttf", "calibrib.ttf"),
             ("tahoma.ttf", "tahomabd.ttf"), ("verdana.ttf", "verdanab.ttf"), ("segoeui.ttf", "segoeuib.ttf"),
             ("times.ttf", "timesbd.ttf")]
HAND_FONTS = ["segoepr.ttf", "segoesc.ttf", "Inkfree.ttf"]
MONO = "consola.ttf"
BRANDS = ["ДЕМОКУРЬЕР", "ОБРАЗЕЦ-ЭКСПРЕСС", "СИНТЕТ-ДОСТАВКА", "ТЕСТ-ЛОГИСТИК"]  # заглушки, не реальные марки
TARIFFS = ["Посылка склад-склад", "Посылка склад-дверь", "Посылка дверь-склад", "Посылка дверь-дверь",
           "Экспресс", "Документы", "Экономичная посылка"]
LAYOUTS = ["table", "thermo", "compact", "handwritten"]
TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
              "abvgdeejziiklmnoprstufhccss_y_eua"))

fake = Faker("ru_RU")
_font_cache = {}


def font(name, size):
    key = (name, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(FONTS + name, size)
    return _font_cache[key]


def fit(name, text, max_w, size):
    """Самый крупный кегль <= size, при котором text влезает в max_w."""
    while size > 10 and font(name, size).getlength(text) > max_w:
        size -= 1
    return font(name, size)


# ---------- поля ----------

def phone(rng):
    return "+79" + "".join(str(rng.randint(0, 9)) for _ in range(9))


def fmt_phone(p, style):
    d = p[2:]
    return [f"+7 ({d[:3]}) {d[3:6]}-{d[6:8]}-{d[8:]}", f"8 {d[:3]} {d[3:6]} {d[6:8]} {d[8:]}",
            f"+7{d}", f"+7 {d[:3]} {d[3:6]}-{d[6:]}"][style]


def person(rng):
    if rng.random() < 0.5:
        return f"{fake.last_name_male()} {fake.first_name_male()} {fake.middle_name_male()}"
    return f"{fake.last_name_female()} {fake.first_name_female()} {fake.middle_name_female()}"


def pvz_code(city, rng):
    lat = "".join(TR.get(c, "") for c in city.lower()).replace("_", "").upper()
    return f"{(lat + 'XXX')[:3]}{rng.randint(1, 999)}"


def make_fields(rng, dims=None):
    """dims=(L, W, H) см — можно задать снаружи (3D-сцена), иначе случайные."""
    if dims is None:
        L = rng.randint(15, 60)
        W = rng.randint(10, L)
        H = rng.randint(5, max(6, int(W * 1.2)))
        dims = (L, W, H)
    L, W, H = dims
    vol = L * W * H
    tariff = rng.choice(TARIFFS)
    if tariff.endswith("склад"):
        mode = "до ПВЗ"
    elif tariff.endswith("дверь"):
        mode = "до двери"
    else:
        mode = rng.choice(["до ПВЗ", "до двери"])
    rcity, scity = fake.city_name(), fake.city_name()
    company = rng.random() < 0.3
    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 296))
    return {
        "track_number": str(rng.randint(10**9, 10**10 - 1)),
        "shipment_type": tariff,
        "delivery_mode": mode,
        "sender_name": fake.company() if company else person(rng),
        "sender_phone": phone(rng),
        "sender_city": scity,
        "recipient_name": person(rng),
        "recipient_phone": phone(rng),
        "recipient_city": rcity,
        "recipient_address": f"{fake.street_address()}, кв. {rng.randint(1, 300)}" if mode == "до двери" else None,
        "pvz_code": pvz_code(rcity, rng) if mode == "до ПВЗ" else None,
        "pvz_address": fake.street_address() if mode == "до ПВЗ" else None,
        "weight_kg": round(min(30.0, max(0.1, vol / 1000 * rng.uniform(0.03, 0.35))), 2),
        "dimensions_cm": [L, W, H],
        "date": date.isoformat(),
        "declared_value_rub": rng.choice([0, 500, 1000, 1500, 3000, 5000, 10000, 25000, 50000])
        or rng.randint(1, 300) * 100,
    }


def disp(f, style):
    """Отображаемые строки (формат на этикетке варьируется, gt хранится канонично)."""
    d = dt.date.fromisoformat(f["date"])
    w = f["weight_kg"]
    L, W, H = f["dimensions_cm"]
    addr = f["recipient_address"] or f"ПВЗ {f['pvz_code']}, {f['pvz_address']}"
    return {
        "date": [d.strftime("%d.%m.%Y"), d.strftime("%d.%m.%y")][style % 2],
        "weight": [f"{w:.2f}".replace(".", ",") + " кг", f"{w:.3f} кг", f"{w:g} кг"][style % 3],
        "dims": [f"{L}×{W}×{H} см", f"{L}x{W}x{H}", f"Д{L} Ш{W} В{H} см"][style % 3],
        "value": f"{f['declared_value_rub']:,}".replace(",", " ") + [" руб.", " р."][style % 2],
        "sphone": fmt_phone(f["sender_phone"], style % 4),
        "rphone": fmt_phone(f["recipient_phone"], (style + 1) % 4),
        "addr": addr,
    }


# ---------- графика ----------

def barcode_img(data, w, h):
    """Code128-C по таблице python-barcode: сам Code128() в 0.16.1 теряет ведущие «99»."""
    assert data.isdigit() and len(data) % 2 == 0, data
    vals = [105] + [int(data[k:k + 2]) for k in range(0, len(data), 2)]
    vals.append((vals[0] + sum(j * v for j, v in enumerate(vals[1:], 1))) % 103)
    bits = "0" * 8 + "".join(CODES[v] for v in vals) + STOP + "11" + "0" * 8
    row = np.array([0 if b == "1" else 255 for b in bits], np.uint8)
    return Image.fromarray(np.tile(row, (10, 1))).resize((w, h), Image.NEAREST)


def qr_img(data, size):
    q = qrcode.QRCode(border=1, box_size=10)
    q.add_data(data)
    return q.make_image().get_image().convert("L").resize((size, size), Image.NEAREST)


def draw_lines(dr, xy, lines, fnt, max_w, gap=6, fill=0):
    x, y = xy
    for t in lines:
        f = fit(fnt[0], t, max_w, fnt[1])
        dr.text((x, y), t, font=f, fill=fill)
        y += f.size + gap
    return y


def layout_table(f, rng, fs):
    W, H = 1000, 700
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    s = rng.randint(0, 5)
    D = disp(f, s)
    reg, bold = fs
    dr.rectangle([0, 0, W, 70], fill=0)
    dr.text((20, 14), rng.choice(BRANDS), font=font(bold, 36), fill=255)
    t = f"НАКЛАДНАЯ № {f['track_number']}"
    dr.text((W - 20 - font(bold, 28).getlength(t), 20), t, font=font(bold, 28), fill=255)
    im.paste(barcode_img(f["track_number"], 560, 110), (20, 85))
    dr.text((20, 198), " ".join(f["track_number"]), font=font(MONO, 26), fill=0)
    dr.text((610, 95), f["shipment_type"], font=fit(bold, f["shipment_type"], 370, 28), fill=0)
    dr.text((610, 140), f"Доставка: {f['delivery_mode']}", font=font(reg, 24), fill=0)
    for i, (title, lines) in enumerate([
        ("ОТПРАВИТЕЛЬ", [f["sender_name"], D["sphone"], f"г. {f['sender_city']}"]),
        ("ПОЛУЧАТЕЛЬ", [f["recipient_name"], D["rphone"], f"г. {f['recipient_city']}", D["addr"]]),
    ]):
        x0 = 20 + i * 485
        dr.rectangle([x0, 240, x0 + 470, 520], outline=0, width=3)
        dr.text((x0 + 12, 248), title, font=font(bold, 24), fill=0)
        draw_lines(dr, (x0 + 12, 285), lines, (reg, 26), 446)
    cells = [("Вес", D["weight"]), ("Габариты", D["dims"]), ("Дата", D["date"]), ("Объявл. ценность", D["value"])]
    for i, (k, v) in enumerate(cells):
        x0 = 20 + i * 200
        dr.rectangle([x0, 535, x0 + 195, 680], outline=0, width=2)
        dr.text((x0 + 8, 543), k, font=font(reg, 20), fill=0)
        dr.text((x0 + 8, 590), v, font=fit(bold, v, 180, 28), fill=0)
    im.paste(qr_img(f["track_number"], 140), (840, 538))
    return im, {"style": s}


def layout_thermo(f, rng, fs):
    W, H = 800, 1200
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    s = rng.randint(0, 5)
    D = disp(f, s)
    reg, bold = fs
    dr.text((30, 25), rng.choice(BRANDS), font=font(bold, 34), fill=0)
    dr.text((30, 70), f["shipment_type"], font=fit(reg, f["shipment_type"], 740, 28), fill=0)
    dr.line([30, 115, 770, 115], fill=0, width=4)
    dr.text((30, 130), f["recipient_city"].upper(), font=fit(bold, f["recipient_city"].upper(), 740, 84), fill=0)
    big = f["pvz_code"] or "ДВЕРЬ"
    dr.rectangle([30, 240, 400, 340], fill=0)
    dr.text((45, 250), big, font=fit(bold, big, 340, 72), fill=255)
    dr.text((430, 255), D["date"], font=font(bold, 36), fill=0)
    dr.text((430, 300), D["weight"], font=font(reg, 32), fill=0)
    im.paste(barcode_img(f["track_number"], 740, 200), (30, 370))
    tn = f["track_number"]
    dr.text((30, 580), f"{tn[:4]} {tn[4:7]} {tn[7:]}", font=font(MONO, 44), fill=0)
    y = draw_lines(dr, (30, 650), ["Получатель:", f["recipient_name"], D["rphone"], D["addr"]], (reg, 32), 740)
    dr.line([30, y + 5, 770, y + 5], fill=0, width=2)
    draw_lines(dr, (30, y + 20), [f"Отправитель: {f['sender_name']}",
                                  f"{D['sphone']}, г. {f['sender_city']}",
                                  f"Габариты: {D['dims']}",
                                  f"Объявл. ценность: {D['value']}"], (reg, 26), 520)
    im.paste(qr_img(tn, 200), (570, 975))
    return im, {"style": s}


def layout_compact(f, rng, fs):
    W, H = 1000, 620
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    s = rng.randint(0, 5)
    D = disp(f, s)
    reg, bold = fs
    dr.rectangle([5, 5, W - 5, H - 5], outline=0, width=4)
    im.paste(qr_img(f["track_number"], 250), (25, 25))
    dr.text((25, 285), f["track_number"], font=font(bold, 38), fill=0)
    dr.text((25, 335), rng.choice(BRANDS), font=font(reg, 24), fill=0)
    dr.text((25, 370), D["date"], font=font(reg, 28), fill=0)
    x = 300
    dr.text((x, 25), f["recipient_city"], font=fit(bold, f["recipient_city"], 670, 64), fill=0)
    draw_lines(dr, (x, 105), [f["recipient_name"], D["rphone"], D["addr"], f["shipment_type"]], (reg, 30), 670, 10)
    dr.line([300, 330, 975, 330], fill=0, width=2)
    draw_lines(dr, (x, 340), [f"От: {f['sender_name']}, {D['sphone']}", f"г. {f['sender_city']}",
                              f"{D['weight']} · {D['dims']} · {D['value']}"], (reg, 24), 670, 6)
    im.paste(barcode_img(f["track_number"], 950, 110), (25, 490))
    return im, {"style": s}


def layout_handwritten(f, rng, fs):
    """Печатный бланк, поля заполнены «от руки»; трек и штрихкод предпечатаны."""
    W, H = 1000, 790
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    s = rng.randint(0, 5)
    D = disp(f, s)
    reg, bold = "times.ttf", "timesbd.ttf"
    hand = rng.choice(HAND_FONTS)
    ink = rng.choice([(20, 40, 150), (30, 30, 30), (10, 70, 160)])
    dr.text((20, 15), f"{rng.choice(BRANDS)} — накладная", font=font(bold, 30), fill=0)
    im.paste(barcode_img(f["track_number"], 380, 80).convert("RGB"), (600, 10))
    dr.text((600, 95), f"№ {f['track_number']}", font=font(bold, 26), fill=0)
    rows = [("Отправитель (ФИО)", f["sender_name"]), ("Телефон отправителя", D["sphone"]),
            ("Город отправителя", f["sender_city"]), ("Получатель (ФИО)", f["recipient_name"]),
            ("Телефон получателя", D["rphone"]), ("Город получателя", f["recipient_city"]),
            ("Адрес / ПВЗ", D["addr"]), ("Тип отправления", f["shipment_type"]),
            ("Вес / габариты", f"{D['weight']}; {D['dims']}"), ("Дата / объявл. ценность", f"{D['date']}; {D['value']}")]
    y = 135
    for k, v in rows:
        dr.rectangle([20, y, 980, y + 60], outline=0, width=2)
        dr.line([300, y, 300, y + 60], fill=0, width=2)
        dr.text((28, y + 18), k, font=font(reg, 22), fill=0)
        fh = fit(hand, v, 660, 30)
        layer = Image.new("RGBA", (680, 60), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((5, 8 + rng.randint(-4, 4)), v, font=fh, fill=ink + (255,))
        layer = layer.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC)
        im.paste(layer, (305 + rng.randint(0, 10), y), layer)
        y += 60
    dr.text((20, y + 15), "Подпись отправителя: ________", font=font(reg, 22), fill=0)
    return im, {"style": s, "hand_font": hand}


LAYOUT_FN = {"table": layout_table, "thermo": layout_thermo, "compact": layout_compact,
             "handwritten": layout_handwritten}


# ---------- аугментации 2D (мятость, шум, перспектива) ----------

def lowfreq(rng, h, w, cells):
    g = rng.standard_normal((cells, max(2, cells * w // h))).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def crumple(img, rng, strength):
    """Карта высот (шум + сгибы) → смещение пикселей + затенение складок."""
    h, w = img.shape[:2]
    hf = sum(lowfreq(rng, h, w, c) * a for c, a in ((3, 1.0), (7, 0.35), (16, 0.1)))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(rng.integers(0, 4)):  # сгибы
        a = rng.uniform(0, np.pi)
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        dist = (xx - x0) * np.sin(a) - (yy - y0) * np.cos(a)
        hf += rng.uniform(0.5, 1.5) * np.exp(-np.abs(dist) / rng.uniform(15, 60))
    gy, gx = np.gradient(hf * strength * 20)
    warped = cv2.remap(img, xx + gx * 3, yy + gy * 3, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    shade = np.clip(1 + 0.3 * (gx * 0.7 - gy * 0.7), 0.7, 1.15)
    return np.clip(warped * shade[..., None], 0, 255)


def augment(im, rng):
    a = np.asarray(im.convert("RGB"), np.float32)
    paper = np.array([rng.uniform(235, 255), rng.uniform(230, 252), rng.uniform(215, 245)], np.float32)
    a = 255 - (255 - a) * rng.uniform(0.75, 1.0)  # выцветшая печать
    a = a / 255 * paper
    strength = rng.uniform(0.2, 1.0)
    a = crumple(a, rng, strength)
    h, w = a.shape[:2]
    # перспектива на фоне
    pad = int(0.15 * max(h, w))
    H2, W2 = h + 2 * pad, w + 2 * pad
    bg = np.empty((H2, W2, 3), np.float32)
    bg[:] = rng.uniform(60, 200) + rng.uniform(-25, 25, 3)
    bg += lowfreq(rng, H2, W2, 6)[..., None] * 15 + rng.normal(0, 6, (H2, W2, 1))
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = 0.06 * min(h, w)
    dst = np.float32([[pad + rng.uniform(-j, j), pad + rng.uniform(-j, j)] for _ in range(4)]) + src
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(a, M, (W2, H2), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W2, H2))[..., None]
    out = warped * mask + bg * (1 - mask)
    # освещение, блюр, шум, JPEG-артефакты
    out *= (1 + 0.25 * lowfreq(rng, H2, W2, 3))[..., None]
    k = int(rng.choice([0, 0, 1, 2]))
    if k:
        out = cv2.GaussianBlur(out, (0, 0), k * 0.6)
    out += rng.normal(0, rng.uniform(1, 6), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 91))])
    out = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    bbox = [float(dst[:, 0].min()), float(dst[:, 1].min()), float(dst[:, 0].max()), float(dst[:, 1].max())]
    return Image.fromarray(out), {"crumple": round(strength, 3), "blur": k, "label_quad": dst.astype(float).round(1).tolist(),
                                  "label_bbox_xyxy": [round(v, 1) for v in bbox]}


def make_label(rng, layout=None, dims=None):
    f = make_fields(rng, dims)
    layout = layout or rng.choice(LAYOUTS)
    fs = rng.choice(FONT_SETS)
    im, meta = LAYOUT_FN[layout](f, rng, fs)
    w, h = im.size
    size_mm = [150, round(150 * h / w)] if w > h else [100, 150]
    return im.convert("RGB"), {"fields": f, "layout": layout, "font": fs[0], "size_px": [w, h],
                               "size_mm": size_mm, **meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="data/labels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.start, a.start + a.n):
        rng = random.Random(a.seed * 1_000_003 + i)
        Faker.seed(a.seed * 1_000_003 + i)
        nrng = np.random.default_rng(a.seed * 1_000_003 + i)
        im, meta = make_label(rng)
        aug, ameta = augment(im, nrng)
        stem = f"{i:06d}"
        im.save(out / f"{stem}.png")
        aug.save(out / f"{stem}_aug.png")
        meta.update(id=stem, image=f"{stem}.png", image_aug=f"{stem}_aug.png", aug=ameta)
        (out / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"labels: {a.n} -> {out}")


if __name__ == "__main__":
    main()
