"""Самопроверка датасета (системный Python, не blenderproc).

python check.py --labels data/labels --render data/render
2D: JSON валиден, файлы есть, QR (cv2) и Code128 (свой декодер ниже) на чистой этикетке == track_number.
3D: изображение есть и размер совпадает, поля этикетки == labels JSON, класс/степень допустимы,
    bbox в кадре, на крупном плане этикетка видна и крупная. Код выхода 1 при любой ошибке.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from barcode.charsets.code128 import CODES, STOP

CLASSES = {"intact", "dent", "tear", "wet", "opened"}
FIELDS = {"track_number", "shipment_type", "delivery_mode", "sender_name", "sender_phone", "sender_city",
          "recipient_name", "recipient_phone", "recipient_city", "recipient_address", "pvz_code", "pvz_address",
          "weight_kg", "dimensions_cm", "date", "declared_value_rub"}
PAT = {p: i for i, p in enumerate(CODES)}
QR = (cv2.QRCodeDetector(), cv2.QRCodeDetectorAruco())  # классический детектор иногда не находит QR


def decode_bits(bits, k):
    """k символов (старт+данные+контрольный) по 11 модулей + стоп 13 модулей."""
    vals = [PAT.get(bits[11 * j:11 * j + 11]) for j in range(k)]
    if None in vals or bits[11 * k:11 * k + 11] != STOP or vals[0] not in (103, 104, 105):
        return None
    if (vals[0] + sum(j * v for j, v in enumerate(vals[1:-1], 1))) % 103 != vals[-1]:
        return None
    out, cset = "", vals[0]
    for v in vals[1:-1]:
        if cset == 105 and v < 100:
            out += f"{v:02d}"
        elif cset != 105 and v < 96:
            out += chr(v + 32)
        elif v in (99, 100):
            cset = {99: 105, 100: 104}[v]
        else:
            return None
    return out


def decode_row(row):
    idx = np.flatnonzero(row)
    if len(idx) < 20:
        return None
    seg = row[idx[0]:idx[-1] + 1]
    for k in range(3, 40):
        n = 11 * k + 13
        if len(seg) < 2 * n:
            break
        bits = "".join("1" if b else "0" for b in seg[((np.arange(n) + 0.5) * len(seg) / n).astype(int)])
        r = decode_bits(bits, k)
        if r:
            return r
    return None


def decode_code128(gray):
    """Ищем зону штрихов (высокие вертикальные полосы) и читаем строку посередине."""
    bw = (gray < 128).astype(np.uint8)
    for gap in (25, 51, 81):  # пробел между штрихами до 4 модулей — ширина модуля зависит от вёрстки
        blob = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
        blob = cv2.morphologyEx(blob, cv2.MORPH_OPEN, np.ones((40, 1), np.uint8))
        _, _, st, _ = cv2.connectedComponentsWithStats(blob)
        for x, y, w, h, _ in sorted(st[1:], key=lambda s: -s[4])[:5]:
            for yy in (y + h // 2, y + h // 3, y + 2 * h // 3):
                r = decode_row(bw[yy, x:x + w])
                if r:
                    return r
    return None


def check_labels(d, errs):
    n = 0
    for jp in sorted(d.glob("[0-9]*.json")):
        m = json.loads(jp.read_text(encoding="utf-8"))
        f, tn = m["fields"], m["fields"]["track_number"]
        e = lambda msg: errs.append(f"{jp.name}: {msg}")
        if set(f) != FIELDS:
            e(f"поля {set(f) ^ FIELDS}")
        for k in ("image", "image_aug"):
            if not (d / m[k]).exists():
                e(f"нет {m[k]}")
        img = cv2.imread(str(d / m["image"]))
        if img is None:
            continue
        if m["layout"] != "handwritten" and all(q.detectAndDecode(img)[0] != tn for q in QR):
            e("QR не читается или != track_number")
        if decode_code128(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) != tn:
            e("Code128 не читается или != track_number")
        n += 1
    return n


def check_render(d, labels, errs):
    n, stat = 0, {}
    for jp in sorted(d.glob("*_*.json")):
        m = json.loads(jp.read_text(encoding="utf-8"))
        e = lambda msg: errs.append(f"{jp.name}: {msg}")
        img = cv2.imread(str(d / m["image"]))
        if img is None:
            e("нет изображения")
            continue
        if [img.shape[1], img.shape[0]] != m["resolution"]:
            e(f"размер {img.shape[:2]} != {m['resolution']}")
        src = json.loads((labels / Path(m["label"]["source_json"]).name).read_text(encoding="utf-8"))
        if m["label"]["fields"] != src["fields"]:
            e("поля этикетки не совпадают с labels JSON")
        if m["box"]["size_cm"] != src["fields"]["dimensions_cm"]:
            e("размер коробки != габаритам в накладной")
        dm = m["damage"]
        if dm["class"] not in CLASSES or not (dm["severity"] == 0) == (dm["class"] == "intact") \
                or dm["severity"] not in (0, 1, 2, 3):
            e(f"класс/степень {dm['class']}/{dm['severity']}")
        x0, y0, x1, y1 = m["label"]["bbox_xyxy"]
        W, H = m["resolution"]
        if not (0 <= x0 <= x1 <= W and 0 <= y0 <= y1 <= H):
            e(f"bbox вне кадра {m['label']['bbox_xyxy']}")
        if m["view"] == "label":
            if not m["label"]["visible"] or (x1 - x0) * (y1 - y0) < 0.15 * W * H:
                e("крупный план: этикетка не видна или мелкая")
        else:
            stat[dm["class"]] = stat.get(dm["class"], 0) + 1
        n += 1
    return n, stat


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(here / "data/labels"))
    ap.add_argument("--render", default=str(here / "data/render"))
    a = ap.parse_args()
    errs = []
    nl = check_labels(Path(a.labels), errs)
    nr, stat = check_render(Path(a.render), Path(a.labels), errs) if Path(a.render).exists() else (0, {})
    for x in errs[:30]:
        print("FAIL", x)
    print(f"labels: {nl}, render frames: {nr}, overview по классам: {stat}, ошибок: {len(errs)}")
    sys.exit(1 if errs or nl == 0 else 0)


if __name__ == "__main__":
    main()
