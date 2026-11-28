"""Фильтрация всех источников (синтетика, открытые, свои): pHash-дедуп, CLIP-релевантность, ПДн → размытие.

python filter.py                  # → data/manifest.jsonl + data/masked/ (копии, где что-то размыто)
python filter.py --selfcheck 40   # recall ПДн на синтетических накладных data/labels (позиции — повторным рендером)

Порядок источников own → open → synth: дубль тестового (своего) фото в train отсеивается.
ПДн: лица (OpenCV YuNet), OCR easyocr ru+en → regex (телефон, e-mail, трек) + Natasha (ФИО, адрес) → размытие строки.
Синтетика и свои фото с нашей накладной: найденное, что совпало с полями известной накладной, — фейк, не размываем
(на синтетике не размываем ничего, считаем только как диагностику). Текст реальных ПДн в манифест не пишется.
Скоринг CLIP (embed_images / embed_texts / pair_scores / relevance) — для этапа 3 (пары «картинка–инструкция»).
"""
import argparse
import csv
import functools
import json
import random
import re
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
DATA = ROOT / "data"
YUNET = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"  # OpenCV Zoo, MIT
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
CLIP_IMG, CLIP_TXT = "clip-ViT-B-32", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
POS = ["картонная коробка", "посылка в картонной коробке", "повреждённая картонная коробка",
       "мокрая картонная коробка", "открытая картонная коробка", "коробки на складе", "посылка на конвейере",
       "накладная на посылке", "наклейка со штрихкодом и адресом", "бумажный документ с текстом", "кассовый чек"]
NEG = ["фотография человека", "животное", "пейзаж природы", "еда на тарелке", "автомобиль на улице",
       "интерьер жилой комнаты", "скриншот экрана телефона", "чёрный пустой кадр", "абстрактный узор"]
OCR_DIGITS = str.maketrans("OОoоЗзlI|q", "0000331119")  # частые путаницы OCR — только для цифровых regex
PII_RE = {  # (regex, по тексту с OCR_DIGITS)
    "phone": (r"(?:\+7|\b8)[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}\b|\+\d[\d\s\-()]{9,16}\d"
              r"|(?<![\d.,])\d{3}[\s\-)]{1,2}\d{3}[\s\-]\d{2}[\s\-]\d{2}(?!\d)", True),
    "email": (r"[\w.+-]+@[\w-]+\.[\w.]+", False),
    "track": (r"\b\d{10,14}\b|\b[A-Z]{2}\d{9}[A-Z]{2}\b", True),
    "name": (r"\bИП\b|[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+(?:вич|вна|чна|ич)\b", False),  # ИП, ФИО с отчеством
    "address": (r"(?i)(?:^|[\s,;(])(?:ул|улица|пр|пр-т|просп|пер|ш|шоссе|наб|пл|б-р|мкр|д|дом|кв|стр|корп|к|пгт)"
                r"[.,:;]?\s+\S*\d", False),  # «ул. Ленина, 5», «д. 38 к 3» — ловит и OCR-мусор вокруг
}
FIELD_LABEL = r"(?i)отправител|получател|фио|телефон|\bтел\b|адрес|sender|recipient|phone|address|\bname\b"


# ---------- CLIP (переиспользуется на этапе 3) ----------

@functools.cache
def _clip():
    import torch
    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(CLIP_IMG, device=dev), SentenceTransformer(CLIP_TXT, device=dev)


def embed_images(images, bs=32):
    """images: пути или PIL. → L2-нормированные эмбеддинги (N, 512), torch."""
    import torch
    out = []
    for k in range(0, len(images), bs):
        batch = [Image.open(x).convert("RGB") if isinstance(x, (str, Path)) else x for x in images[k:k + bs]]
        out.append(_clip()[0].encode(batch, convert_to_tensor=True, normalize_embeddings=True))
    return torch.cat(out)


def embed_texts(texts):
    """Мультиязычный текстовый энкодер, выровненный с CLIP ViT-B/32 (до 128 токенов, длиннее — обрезается)."""
    return _clip()[1].encode(list(texts), convert_to_tensor=True, normalize_embeddings=True)


def pair_scores(images, texts):
    """Косинус для пар (images[i], texts[i]) — CLIP-score «картинка–инструкция»."""
    return (embed_images(images) * embed_texts(texts)).sum(-1).cpu().numpy()


def relevance(img_emb, pos=POS, neg=NEG, t=100.0):
    """Zero-shot: доля вероятности softmax(t·cos) на положительных промптах + лучший промпт."""
    sim = img_emb @ embed_texts(list(pos) + list(neg)).T
    p = (sim * t).softmax(-1).cpu().numpy()
    best = sim.argmax(-1).cpu().numpy()
    return p[:, :len(pos)].sum(-1), [(list(pos) + list(neg))[b] for b in best]


# ---------- ПДн ----------

@functools.cache
def _pii_models():
    import easyocr
    from natasha import AddrExtractor, Doc, MorphVocab, NewsEmbedding, NewsNERTagger, Segmenter
    if not YUNET.exists():  # Haar на бетоне/картоне давал ~20% ложных «лиц»
        import urllib.request
        urllib.request.urlretrieve(YUNET_URL, YUNET)
    face = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), score_threshold=0.8)
    reader = easyocr.Reader(["ru", "en"], gpu=True, verbose=False)
    seg, ner = Segmenter(), NewsNERTagger(NewsEmbedding())
    addr = AddrExtractor(MorphVocab())

    def nlp(text):  # Natasha на одной OCR-строке; КАПС → Title, иначе NER видит ORG
        t = text.title() if text.isupper() else text
        d = Doc(t)
        d.segment(seg)
        d.tag_ner(ner)
        out = [("name", t[s.start:s.stop]) for s in d.spans if s.type == "PER"]
        return out + [("address", t[m.start:m.stop]) for m in addr(t)]
    return face, reader, nlp


def find_pii(rgb):
    """rgb: np.uint8 HxWx3. → [{"type", "text", "box": [x0, y0, x1, y1], "conf"}]; box — вся OCR-строка."""
    face, reader, nlp = _pii_models()
    face.setInputSize((rgb.shape[1], rgb.shape[0]))
    faces = face.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
    hits = [{"type": "face", "text": "", "box": [int(x), int(y), int(x + w), int(y + h)], "conf": round(float(f[-1]), 3)}
            for f in ([] if faces is None else faces) for x, y, w, h in [f[:4]]]
    lines = []
    for quad, text, conf in reader.readtext(rgb, batch_size=8):
        q = np.asarray(quad)
        box = [int(q[:, 0].min()), int(q[:, 1].min()), int(np.ceil(q[:, 0].max())), int(np.ceil(q[:, 1].max()))]
        lines.append((box, text, conf))
        found = [(k, m.group().strip(" ,;(")) for k, (rx, dig) in PII_RE.items()
                 for m in re.finditer(rx, text.translate(OCR_DIGITS) if dig else text)] + nlp(text)
        hits += [{"type": k, "text": s, "box": box, "conf": round(float(conf), 3)} for k, s in found]
    # бланк: значение рядом с подписью ПДн-поля (рукопись OCR не читает, а подпись — читает). ponytail: только
    # та же строка ±1 высота, без разбора таблиц; ценой — лишнее размытие соседних колонок
    labels = [b for b, t, _ in lines if re.search(FIELD_LABEL, t)]
    for box, text, conf in lines:
        cy = (box[1] + box[3]) / 2
        if not re.search(FIELD_LABEL, text) and any(l[1] - (l[3] - l[1]) <= cy <= l[3] + (l[3] - l[1]) for l in labels):
            hits.append({"type": "field", "text": text, "box": box, "conf": round(float(conf), 3)})
    return hits


def is_fake(text, known):
    """Совпадает ли найденное с полями известной (нашей синтетической) накладной."""
    d = re.sub(r"\D", "", text)
    if len(d) >= 7 and any(d[-10:] in re.sub(r"\D", "", k) for k in known):
        return True
    toks = re.findall(r"[a-zа-яё0-9]{3,}", text.lower())
    ktoks = set(re.findall(r"[a-zа-яё0-9]{3,}", " ".join(known).lower()))
    return bool(toks) and sum(t in ktoks for t in toks) * 2 >= len(toks)


def blur_boxes(rgb, boxes, pad=4):
    out = rgb.copy()
    h, w = rgb.shape[:2]
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = cv2.GaussianBlur(out[y0:y1, x0:x1], (0, 0), max(6.0, (y1 - y0) / 3))
    return out


# ---------- источники ----------

DARK_BG = {"rf_wayfair"}  # коробка ~10% кадра на чёрном конвейере: без обрезки pHash и CLIP видят только фон


def crop_box(im, t=40, k=25):
    """Кадр → bbox самой большой светлой области (открытие k×k стирает тонкие рельсы конвейера)."""
    m = cv2.morphologyEx((np.asarray(im.convert("L")) > t).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return im
    x, y, w, h, _ = st[1 + st[1:, 4].argmax()]
    return im.crop((x, y, x + w, y + h))


def known_values(fields):
    return [str(v) for v in fields.values() if v not in (None, "")]


def collect():
    recs = []
    own = DATA / "real" / "own"
    gold = {}
    if (own / "gold.csv").exists():
        with open(own / "gold.csv", encoding="utf-8-sig", newline="") as f:
            gold = {r["file"]: r for r in csv.DictReader(f)}
    for p in sorted(own.glob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            wid = (gold.get(p.name) or {}).get("waybill_id", "").strip()
            lj = DATA / "labels_own" / f"{wid.zfill(6)}.json"
            known = known_values(json.loads(lj.read_text(encoding="utf-8"))["fields"]) if wid and lj.exists() else []
            recs.append({"path": p, "source": "own", "license": "собственная", "split": "test", "known": known})
    meta = DATA / "real" / "open" / "meta.jsonl"
    for line in meta.read_text(encoding="utf-8").splitlines() if meta.exists() else []:
        m = json.loads(line)
        recs.append({"path": DATA / "real" / "open" / m["file"], "source": m["source"], "license": m["license"],
                     "split": "train", "known": [], "orig_label": m["orig_label"]})
    lic = "собственная синтетика (ПДн фейковые, ассеты CC0)"
    for p in sorted((DATA / "labels").glob("*_aug.png")):
        f = json.loads(p.with_name(p.name.replace("_aug.png", ".json")).read_text(encoding="utf-8"))["fields"]
        recs.append({"path": p, "source": "synth_2d", "license": lic, "split": "train", "known": known_values(f)})
    for p in sorted((DATA / "render").glob("*.png")):
        f = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["label"]["fields"]
        recs.append({"path": p, "source": "synth_3d", "license": lic, "split": "train", "known": known_values(f)})
    return recs


def run(a):
    recs = collect()
    print(f"изображений: {len(recs)}")
    kept = []  # ponytail: O(n²) по хэшам, при >50k картинок — BK-tree/faiss
    for r in recs:
        im = Image.open(r["path"]).convert("RGB")
        r["size"] = list(im.size)
        if r["source"] in DARK_BG:
            im = r["crop"] = crop_box(im)
        # документы одного шаблона (инвойсы, накладные) в 8×8 почти совпадают (разные инвойсы — до 0 бит),
        # поэтому для них 16×16 и сравнение только с документами
        r["hash"] = imagehash.phash(im, hash_size=16 if r.get("orig_label") == "document" or r["source"] == "synth_2d" else 8)
        r["flags"] = ["blank"] if np.asarray(im.convert("L")).std() < 4 else []
        dup = next((k for k in kept if k["hash"].hash.shape == r["hash"].hash.shape
                    and r["hash"] - k["hash"] <= a.phash_thr), None)
        if dup:
            r["flags"].append("duplicate")
            r["dup_of"] = dup["path"].relative_to(DATA).as_posix()
        else:
            kept.append(r)
    rel, best = relevance(embed_images([r.get("crop", r["path"]) for r in recs]))
    for r, p, b in zip(recs, rel, best):
        r["clip_rel"], r["clip_best"] = round(float(p), 3), b
        if p < a.clip_thr:
            r["flags"].append("irrelevant")
    out = DATA / "masked"
    man = DATA / "manifest.jsonl"
    done = {}  # --resume: строки прошлого (оборванного) прогона, ПДн для них не пересчитываем
    if a.resume and man.exists():
        for line in man.read_text(encoding="utf-8").splitlines():
            try:
                done[json.loads(line)["path"]] = line
            except ValueError:
                pass  # обрезанная последняя строка
    with open(man, "w", encoding="utf-8", buffering=1) as fo:  # построчный flush: при падении манифест не теряется
        for n, r in enumerate(recs):
            rel_path = r["path"].relative_to(DATA).as_posix()
            if rel_path in done and json.loads(done[rel_path])["flags"] == r["flags"]:
                fo.write(done[rel_path] + "\n")
                continue
            keep = not r["flags"]
            pii, masked = [], None
            if keep:
                rgb = np.asarray(Image.open(r["path"]).convert("RGB"))
                for h in find_pii(rgb):
                    h["fake"] = is_fake(h["text"], r["known"]) if r["known"] else False
                    pii.append(h)
                boxes = [h["box"] for h in pii if not h["fake"]] if not r["source"].startswith("synth") else []
                if boxes:
                    masked = out / r["path"].relative_to(DATA).with_suffix(".jpg")
                    masked.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(blur_boxes(rgb, boxes)).save(masked, quality=92)
            fo.write(json.dumps({
                "path": rel_path, "source": r["source"], "license": r["license"], "split": r["split"],
                "orig_label": r.get("orig_label"), "size": r["size"], "phash": str(r["hash"]),
                "clip_rel": r["clip_rel"], "clip_best": r["clip_best"], "flags": r["flags"], "dup_of": r.get("dup_of"),
                "keep": keep,
                "pii": [{"type": h["type"], "box": h["box"], "conf": h["conf"], "fake": h["fake"],
                         **({"text": h["text"]} if h["fake"] else {})} for h in pii],  # реальные ПДн текстом не пишем
                "pii_masked": len(boxes) if keep else 0,
                "use_path": masked.relative_to(DATA).as_posix() if masked else rel_path,
            }, ensure_ascii=False) + "\n")
            if n % 100 == 0:
                print(f"  ПДн: {n}/{len(recs)}", flush=True)
    stats = {}
    for r in recs:
        s = stats.setdefault(r["source"], {"всего": 0, "оставлено": 0})
        s["всего"] += 1
        s["оставлено"] += not r["flags"]
        for f in r["flags"]:
            s[f] = s.get(f, 0) + 1
    for k, v in stats.items():
        print(k, v)


# ---------- самопроверка ПДн на синтетических накладных ----------

PII_FIELDS = {"sender_name": "name", "recipient_name": "name", "sender_phone": "phone", "recipient_phone": "phone",
              "recipient_address": "address", "pvz_address": "address"}
ALPH = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"


def scramble(s):
    """Та же длина, другие символы: буква → через 7 по алфавиту, цифра → +5."""
    def ch(c):
        lo = c.lower()
        if lo in ALPH:
            n = ALPH[(ALPH.index(lo) + 7) % len(ALPH)]
            return n.upper() if c.isupper() else n
        return str((int(c) + 5) % 10) if c.isdigit() else c
    return "".join(ch(c) for c in s)


def gt_masks(i, seed=0):
    """Повторяем gen_labels.main() для этикетки i, затем перерисовываем с изменённым полем: diff = где поле на бланке."""
    import gen_labels as G
    from faker import Faker
    rng = random.Random(seed * 1_000_003 + i)
    Faker.seed(seed * 1_000_003 + i)
    f = G.make_fields(rng)
    layout, fs = rng.choice(G.LAYOUTS), rng.choice(G.FONT_SETS)
    st = rng.getstate()
    base = np.asarray(G.LAYOUT_FN[layout](f, rng, fs)[0].convert("RGB"), np.int16)
    masks = {}
    for k in PII_FIELDS:
        if f.get(k):
            rng.setstate(st)
            alt = np.asarray(G.LAYOUT_FN[layout]({**f, k: scramble(f[k])}, rng, fs)[0].convert("RGB"), np.int16)
            m = np.abs(base - alt).max(-1) > 60
            if m.sum() > 30:  # поле есть на этой вёрстке
                masks[k] = m
    return base.astype(np.uint8), layout, masks


def selfcheck(a):
    rows = []
    for p in sorted((DATA / "labels").glob("[0-9]*.json"))[:a.selfcheck]:
        i = int(p.stem)
        meta = json.loads(p.read_text(encoding="utf-8"))
        base, layout, masks = gt_masks(i)
        clean = np.asarray(Image.open(p.with_suffix(".png")).convert("RGB"))
        assert (clean == base).all(), f"{p.stem}: повторный рендер не совпал с сохранённым PNG"
        aug = np.asarray(Image.open(p.with_name(meta["image_aug"])).convert("RGB"))
        h, w = base.shape[:2]
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                        np.float32(meta["aug"]["label_quad"]))
        for variant, img in (("clean", clean), ("aug", aug)):
            hits = find_pii(img)
            cover = np.zeros(img.shape[:2], bool)
            for x0, y0, x1, y1 in (hh["box"] for hh in hits):
                cover[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = True
            blurred = blur_boxes(img, [hh["box"] for hh in hits]).astype(np.int16)
            for k, m in masks.items():
                if variant == "aug":
                    m = cv2.warpPerspective(m.astype(np.uint8), M, (img.shape[1], img.shape[0])) > 0
                cov = float(cover[m].mean())
                changed = float((np.abs(blurred - img.astype(np.int16)).max(-1)[m] > 20).mean())
                text_ok = any(hh["type"] == PII_FIELDS[k] and is_fake(hh["text"], [meta["fields"][k]]) for hh in hits)
                rows.append({"id": p.stem, "layout": layout, "variant": variant, "field": k, "coverage": cov,
                             "found": cov >= 0.5, "blurred": changed >= 0.5, "text_match": text_ok})
    (DATA / "selfcheck_pii.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
    print(f"{'группа':34s} n   found  blurred  text_match")
    keys = [("variant",), ("variant", "field"), ("variant", "layout")]
    for key in keys:
        groups = {}
        for r in rows:
            groups.setdefault(tuple(r[k] for k in key), []).append(r)
        for g, rs in sorted(groups.items()):
            print(f"{'/'.join(g):34s} {len(rs):3d} {np.mean([r['found'] for r in rs]):6.2f} "
                  f"{np.mean([r['blurred'] for r in rs]):7.2f} {np.mean([r['text_match'] for r in rs]):9.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phash-thr", type=int, default=6, help="Хэмминг pHash (из 64 бит), ≤ — дубль")
    # 0.3: при 0.5 улетают 18/76 инвойсов (CLIP видит в них «скриншот»); ниже 0.3 — CCTV-кадры package_seg
    # с цветовой аугментацией Roboflow, где коробки почти не видны
    ap.add_argument("--clip-thr", type=float, default=0.3, help="P(релевантно) ниже — отсев")
    ap.add_argument("--resume", action="store_true", help="взять готовые строки из data/manifest.jsonl (после падения)")
    ap.add_argument("--selfcheck", type=int, default=0, help="N накладных data/labels для проверки recall ПДн")
    a = ap.parse_args()
    selfcheck(a) if a.selfcheck else run(a)


if __name__ == "__main__":
    main()
