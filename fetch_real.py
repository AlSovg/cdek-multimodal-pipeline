"""Скачивает открытые реальные фото (коробки, повреждения, документы) в data/real/open/<source>/.

python fetch_real.py [source ...]   (~2.9 ГБ трафика, на диске ~366 МБ: всё пережимается в JPEG ≤1280 px)
Аккаунты/ключи не нужны (HF, Zenodo, GitHub, публичные датасеты Kaggle, картинки Roboflow Universe). Лицензии и URL — в data/real/SOURCES.md,
на картинку — data/real/open/meta.jsonl (file, source, license, url, orig_label). Открытые фото — только train.
"""
import http.client
import io
import json
import random
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from remotezip import RemoteZip

OUT = Path(__file__).parent / "data" / "real" / "open"
HF = "https://huggingface.co/datasets/{}/resolve/main/{}"
MAX_SIDE = 1280
SOURCES = {  # source -> (лицензия, страница)
    "gabriel8_cardboard": ("CC BY-NC-SA 4.0 (NC — только исследование)",
                           "https://huggingface.co/datasets/Gabriel8/cardboard-box-anomaly-detection"),
    "parcel2d_real": ("CC BY 4.0", "https://zenodo.org/records/8031971"),
    "package_seg": ("не указана (research-only, не распространять)",
                    "https://docs.ultralytics.com/datasets/segment/package-seg"),
    "cord_v2": ("CC BY 4.0", "https://huggingface.co/datasets/naver-clova-ix/cord-v2"),
    "invoices_donut": ("MIT", "https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1"),
    "kaggle_warehouse": ("CC0", "https://www.kaggle.com/datasets/zoya77/warehouse-delivery-box-detection-dataset"),
    "kaggle_cardboard": ("CC0", "https://www.kaggle.com/datasets/dataclusterlabs/cardboard-object-detection"),
    "rf_wayfair": ("CC BY 4.0", "https://universe.roboflow.com/sam-avila-fzig4/wayfair-autoannotate"),
}


def fetch(url, tries=4):
    req = urllib.request.Request(url, headers={"User-Agent": "stips-prototype/1.0"})
    for i in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=300).read()
        except (OSError, http.client.HTTPException):  # обрыв соединения (IncompleteRead) на длинной докачке
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def save(get, source, name, url, label, rows):
    """get — bytes или функция без аргументов (качаем только то, чего ещё нет на диске)."""
    dst = OUT / source / f"{name}.jpg"
    if not dst.exists():
        im = Image.open(io.BytesIO(get() if callable(get) else get))
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))  # JPEG декодируется сразу уменьшенным (оригиналы Wayfair 8192×6000)
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=90)
    rows.append({"file": dst.relative_to(OUT).as_posix(), "source": source, "license": SOURCES[source][0],
                 "url": url, "orig_label": label})


def gabriel8(rows, rng, n_bad=200, n_good=80):
    """553 фото 43 коробок (13 целых, 30 с дефектами), 2 телефона, пол/2 конвейера; оригиналы 1.5–3 МБ."""
    repo = "Gabriel8/cardboard-box-anomaly-detection"
    tree = json.loads(fetch(f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"))
    jpgs = sorted(x["path"] for x in tree if x["path"].endswith(".jpg"))
    for lab, n in (("bad", n_bad), ("good", n_good)):
        for p in sorted(rng.sample([p for p in jpgs if f"/{lab}/" in p], n)):
            url = HF.format(repo, p)
            save(lambda: fetch(url), "gabriel8_cardboard", Path(p).stem, url, lab, rows)


def parcel2d(rows, rng, n=150):
    """~580 сцен с кубическими посылками, PNG ~2 МБ; zip 2.3 ГБ, тянем только нужные файлы по HTTP Range."""
    url = "https://zenodo.org/api/records/8031971/files/parcel2d_real.zip/content"
    with RemoteZip(url) as z:
        names = sorted(i.filename for i in z.infolist() if i.filename.endswith("00_rgb.png"))
        for f in sorted(rng.sample(names, n)):
            save(lambda: z.read(f), "parcel2d_real", f.split("/")[-2], f"{url}#{f}", "parcel", rows)


def package_seg(rows, rng, n=400):
    """2197 фото складов/конвейеров с посылками (Roboflow-происхождение, лицензия не опубликована)."""
    url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/package-seg.zip"
    z = zipfile.ZipFile(io.BytesIO(fetch(url)))
    names = sorted(f for f in z.namelist() if "/images/" in "/" + f and f.lower().endswith((".jpg", ".jpeg", ".png")))
    for f in sorted(rng.sample(names, n)):
        save(z.read(f), "package_seg", Path(f).stem[:60], f"{url}#{f}", "package", rows)


def kaggle(rows, rng, ref, source, label, n=None):
    """Публичный датасет Kaggle: анонимный download отдаёт zip с поддержкой Range — тянем только нужные файлы."""
    url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
    with RemoteZip(url) as z:
        names = sorted(f for f in z.namelist() if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for f in sorted(rng.sample(names, n)) if n else names:
            save(lambda: z.read(f), source, Path(f).stem[:60], f"{url}#{f}", label, rows)


def wayfair(rows):
    """1818 ч/б кадров линейной камеры конвейера Wayfair (вид сверху), классы dent/tear/hole/small/large + box.
    Список id+классы снят через Roboflow MCP (universe_dataset_images_search) в data/real/wayfair_list.jsonl;
    original.jpg (~750 КБ) отдаются без ключа. На ярлыках реальные адреса: при ≤1280 px не читаются, оригиналы не храним."""
    items = [json.loads(l) for l in (OUT.parent / "wayfair_list.jsonl").read_text(encoding="utf-8").splitlines()]

    def one(r, out):
        label = "+".join(sorted(k for k in r["classes"] if k != "box")) or "intact"
        save(lambda: fetch(r["url"]), "rf_wayfair", r["id"], r["url"], label, out)

    with ThreadPoolExecutor(8) as ex:  # сначала параллельно качаем, потом строки meta в порядке списка
        list(ex.map(lambda r: one(r, []), items))
    for r in items:
        one(r, rows)


def parquet(rows, repo, files, source):
    for f in files:
        url = HF.format(repo, f)
        t = pq.read_table(io.BytesIO(fetch(url)), columns=["image"]).to_pylist()
        for i, r in enumerate(t):
            save(r["image"]["bytes"], source, f"{Path(f).stem.split('-')[0]}_{i:04d}", url, "document", rows)


def main(only=()):
    """only — имена источников: докачать только их, остальные строки meta.jsonl сохранить."""
    rng = random.Random(0)
    meta = OUT / "meta.jsonl"
    rows = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines()
            if only and json.loads(l)["source"] not in only] if meta.exists() else []
    steps = {
        "gabriel8_cardboard": lambda: gabriel8(rows, rng),
        "parcel2d_real": lambda: parcel2d(rows, rng),
        "package_seg": lambda: package_seg(rows, rng),
        "cord_v2": lambda: parquet(rows, "naver-clova-ix/cord-v2",
                                   ["data/test-00000-of-00001-9c204eb3f4e11791.parquet"], "cord_v2"),
        "invoices_donut": lambda: parquet(rows, "katanaml-org/invoices-donut-data-v1",
                                          ["data/test-00000-of-00001-56af6bd5ff7eb34d.parquet",
                                           "data/validation-00000-of-00001-b8a5c4a6237baf25.parquet"], "invoices_donut"),
        "kaggle_warehouse": lambda: kaggle(rows, rng, "zoya77/warehouse-delivery-box-detection-dataset",
                                           "kaggle_warehouse", "warehouse", n=300),
        "kaggle_cardboard": lambda: kaggle(rows, rng, "dataclusterlabs/cardboard-object-detection",
                                           "kaggle_cardboard", "cardboard"),
        "rf_wayfair": lambda: wayfair(rows),
    }
    for s, step in steps.items():
        if not only or s in only:
            step()
    meta.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for s in SOURCES:
        print(f"{s}: {sum(r['source'] == s for r in rows)}")


if __name__ == "__main__":
    main(sys.argv[1:])
