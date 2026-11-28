"""Этап 3: инструкции T1/T2/T3 — синтетика по шаблонам из gt, реальные фото через VLM; судья; выборка для человека.

python instruct.py synth [--paraphrase 6]   # синтетика без VLM → data/instruct/synth.jsonl (перефразы вопросов — генератором, кэш)
python instruct.py real --pilot             # ~300 реальных фото → генератор → data/instruct/real.jsonl (возобновляемо)
python instruct.py real                     # все keep-фото выбранных источников (полный прогон)
python instruct.py judge                    # судья по synth+real → judge.jsonl; CLIP по первому абзацу → clip.json
python instruct.py neg [--judge B]          # чувствительность судьи: 30 испорченных + 30 исходных синтетических ответов
python instruct.py review                   # ~5%стратифицированно → review.csv (колонки human_* пустые)
python instruct.py agree                    # после ручной разметки review.csv: согласие судья–человек
python instruct.py stats                    # примеры, отсев судьёй, скорость и стоимость по источникам/задачам

Задачи: T1 — накладная → JSON полей; T1doc — документ → JSON реквизитов; T2 — класс/степень/место + черновик акта;
T3 — описание посылки. Маппинг источников → задач и обоснование — README, раздел «Этап 3».
"""
import argparse
import csv
import json
import math
import random
import re
import threading
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from llm import LLM, parse_json

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = DATA / "instruct"
GEN, JUDGE = "yandex-qwen", "nvidia-nemotron"  # судья другого семейства: Nemotron 3.5 Super VL 120B (NVIDIA API)
# neg: Nemotron 28/30 испорченных отсеяно (3/30 ложно), Llama 3.2 90B 10/30, Qwen2.5-VL 7B локально 9/30 (оценки —
# judge_qwen7.jsonl), Gemma 3 4B 0/30 (judge_gemma.jsonl). Gemini 2.5 Flash — 140 оценок до конца кредитов OpenRouter
# (judge_gemini.jsonl). Прежние оценки служат сверкой в stats.
PARA_LLM = "yandex-alice"  # перефраз вопросов — текстовая модель (у Qwen3.6 русские перефразы корявые)
THRESH = 3  # пример проходит, если минимальная из четырёх оценок судьи ≥ THRESH
CRIT = ["image", "correct", "russian", "useful"]
DOC_KEYS = ["doc_type", "number", "date", "total", "currency"]
TASKS = {  # реальные источники → задачи (kaggle_warehouse, package_seg исключены — см. README)
    "rf_wayfair": ["T2", "T3"], "gabriel8_cardboard": ["T2"], "parcel2d_real": ["T3"],
    "kaggle_cardboard": ["T2", "T3"], "cord_v2": ["T1doc"], "invoices_donut": ["T1doc"],
}
PILOT = {"rf_wayfair": 150, "gabriel8_cardboard": 40, "parcel2d_real": 40, "kaggle_cardboard": 30,
         "cord_v2": 20, "invoices_donut": 20}
WF_QUOTA = {"intact": 50, "dent": 40, "tear/hole": 40, "dent+tear/hole": 20}  # пилот Wayfair, стратификация по метке
TASK_RU = {"T1": "извлечение полей накладной СДЭК в JSON", "T1doc": "извлечение реквизитов документа в JSON",
           "T2": "классификация повреждения упаковки и черновик акта", "T3": "описание посылки"}

Q = {
    "T1": ["Извлеки данные из накладной СДЭК на фото и верни JSON с полями: {fields}.",
           "Прочитай накладную и заполни JSON с ключами {fields}. Отсутствующие поля — null.",
           "Распознай этикетку посылки. Ответ — только JSON с ключами {fields}.",
           "Какие {fields} указаны в накладной? Ответь JSON-объектом.",
           "Перенеси данные с накладной в JSON (поля: {fields}).",
           "Оцифруй накладную СДЭК: верни JSON с полями {fields}, пустые — null."],
    "T1doc": ["Извлеки реквизиты документа в JSON: {fields}.",
              "Прочитай документ на фото и верни JSON с ключами {fields}. Нечитаемое — null.",
              "Оцифруй документ: нужен JSON с полями {fields}.",
              "Какие {fields} у этого документа? Ответь JSON-объектом."],
    "T2": ["Есть ли повреждения у посылки? Укажи класс, степень и место, затем составь черновик акта.",
           "Осмотри коробку: определи тип повреждения, его степень (0–3) и расположение. Подготовь черновик акта.",
           "Оцени состояние упаковки по фото и составь черновик акта приёмки.",
           "Классифицируй повреждение упаковки (класс, степень, место) и набросай текст акта.",
           "Посылка пришла на ПВЗ. Опиши повреждения упаковки для акта: класс, степень, место.",
           "Проверь коробку на вмятины, разрывы, намокание и следы вскрытия. Ответ: класс, степень, место и черновик акта."],
    "T3": ["Опиши посылку на фото.",
           "Опиши внешний вид коробки: цвет, размер, упаковку, маркировку, состояние.",
           "Что видно на изображении? Опиши отправление.",
           "Дай краткое описание посылки для карточки отправления.",
           "Как выглядит эта коробка? Опиши её."],
}
PARA_FILE = OUT / "paraphrases.json"
PARA = json.loads(PARA_FILE.read_text(encoding="utf-8")) if PARA_FILE.exists() else {}

SYS = ("Ты — сотрудник пункта выдачи СДЭК, принимающий и осматривающий отправления. Отвечай по-русски и только о том, "
       "что действительно видно на изображении. Размытые, закрытые и нечитаемые фрагменты не восстанавливай и не додумывай.")
FMT = {
    "T2": "Ответь строго в формате из двух абзацев:\n"
          "Класс: <целая | вмятина | разрыв | намокание | вскрытие; несколько — через запятую>; степень: <0–3> "
          "(<нет | незначительное | умеренное | сильное>); место: <где на коробке; для целой — «—»>.\n"
          "Черновик акта: <3–5 предложений официально-делового стиля: что обнаружено, где, степень, состояние упаковки, "
          "рекомендация — вручение с отметкой в акте / проверка вложения при получателе / вскрытие комиссией с описью>.",
    "T3": "Опиши в 2–4 предложениях: вид упаковки, цвет, примерный размер (небольшая / средняя / крупная), чем заклеена, "
          "маркировка и наклейки (текст накладной не переписывай), видимые повреждения или их отсутствие, обстановка. "
          "Без списков и заголовков.",
    "T1doc": "Ответь только JSON-объектом с ключами: doc_type (тип документа по-русски, например «кассовый чек» или "
             "«счёт (инвойс)»), number (номер документа), date (дата ГГГГ-ММ-ДД), total (итоговая сумма числом), "
             "currency (код валюты ISO 4217). Если значения нет, оно размыто, закрыто или нечитаемо — null, "
             "ничего не угадывай. Имена, телефоны и адреса не выписывай.",
}
JUDGE_PROMPT = """Оцени пример из обучающего датасета мультимодального ассистента СДЭК.
Задача: {task}.
Вопрос пользователя: {q}
Ответ ассистента: {a}

Поставь целые оценки 1–5 (5 — отлично, 3 — приемлемо с мелкими недочётами, 1 — неприемлемо):
- image: соответствие изображению — всё упомянутое действительно видно, нет выдуманных деталей;
- correct: корректность — верны факты, значения полей, класс, степень и место повреждения; соблюдён формат из вопроса;
- russian: грамотный и естественный русский язык (в JSON — строковые значения и их уместность);
- useful: полезность для сотрудника пункта выдачи — ответ полный и по делу.
null для того, что на фото нечитаемо или отсутствует, — правильный ответ, а не ошибка. Изображение может быть \
синтетическим рендером — оценивай его как обычное фото.
Ответь только JSON: {{"image": n, "correct": n, "russian": n, "useful": n, "comment": "одна короткая фраза по-русски"}}"""


def rng(id_):
    return random.Random(zlib.crc32(id_.encode()))


def question(task, id_, fields=None):
    q = rng(id_ + "/q").choice(Q[task] + PARA.get(task, []))
    return q.replace("{fields}", ", ".join(fields)) if fields else q


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def manifest():
    return [r for r in read_jsonl(DATA / "manifest.jsonl") if r["keep"] and r["split"] == "train"]


# ---------- синтетика: ответы из gt по шаблонам ----------

DENT = {"corner": "вмятина угла", "edge": "вмятина ребра", "face": "вмятина грани"}
FACE_AT = {"верхняя грань (клапаны)": "на верхней грани", "боковая грань": "на боковой грани",
           "передняя грань": "на передней грани"}
TAPE_BY = {"белый": "белым", "коричневый": "коричневым", "прозрачный": "прозрачным"}
ADVICE = {1: "Повреждение незначительное, целостность упаковки не нарушена; рекомендуется вручение с отметкой в акте.",
          2: "Рекомендуется проверить вложение в присутствии получателя и зафиксировать результат в акте.",
          3: "Целостность упаковки нарушена; рекомендуется вскрытие отправления комиссией с описью вложения и фотофиксацией."}


def damage_ru(dm):
    c = dm["class"]
    if c == "dent":
        return DENT.get(dm.get("kind"), "вмятина")
    if c == "tear":
        return "разрыв гофрокартона со сквозным отверстием"
    if c == "wet":
        return "следы намокания картона"
    if c == "opened":
        k = dm.get("kind", "")
        return f"признаки вскрытия: {k}" + (f" ({dm['retape_color_ru']})" if dm.get("retape_color_ru") else "")
    return ""


def t2_answer(d):
    dm, b = d["damage"], d["box"]
    head = f"Класс: {dm['class_ru']}; степень: {dm['severity']} ({dm['severity_ru']}); место: {dm.get('location_ru') or '—'}."
    pack = f"Упаковка: {b['color_ru']} короб из гофрокартона, заклеен {TAPE_BY.get(b['tape_ru'], b['tape_ru'])} скотчем."
    if dm["class"] == "intact":
        act = (f"При осмотре отправления повреждений упаковки не выявлено. {pack} Следов намокания и вскрытия нет. "
               "Отправление принято без замечаний.")
    else:
        act = (f"При осмотре отправления выявлено повреждение упаковки: {damage_ru(dm)}. Место повреждения: "
               f"{dm['location_ru']}. Степень повреждения: {dm['severity_ru']}. {pack} {ADVICE[dm['severity']]}")
    return f"{head}\nЧерновик акта: {act}"


def t3_answer(d):
    dm, b, lab = d["damage"], d["box"], d["label"]
    size = max(b["size_cm"])
    size = "небольшая" if size < 25 else "средняя" if size < 45 else "крупная"
    color = re.sub(r"ый$", "ая", b["color_ru"]).capitalize()
    s = [f"{color} {size} коробка из гофрокартона, заклеена {TAPE_BY.get(b['tape_ru'], b['tape_ru'])} скотчем."]
    if b["markings"]:
        s.append("На коробке маркировка " + " и ".join(f"«{m}»" for m in b["markings"]) + ".")
    s.append(f"Накладная СДЭК наклеена {FACE_AT.get(lab['face_ru'], 'на коробке')}." if lab["visible"]
             else "Накладная на видимых гранях не видна.")
    s.append("Видимых повреждений нет." if dm["class"] == "intact"
             else f"Повреждение: {damage_ru(dm)} ({dm['location_ru']}), степень — {dm['severity_ru']}.")
    return " ".join(s)


def t1_rec(src, stem, img, fields):
    id_ = f"{src}/{stem}/T1"
    R, keys = rng(id_), list(fields)
    if R.random() < 0.5:  # половина вопросов — на подмножество полей
        pick = set(R.sample(keys, R.randint(3, 6)))
        keys = [k for k in keys if k in pick]
    gt = {k: fields[k] for k in keys}
    return {"id": id_, "task": "T1", "image": img, "question": question("T1", id_, keys),
            "answer": json.dumps(gt, ensure_ascii=False), "gt": gt}


def synth(a):
    if a.paraphrase:
        paraphrase(a.paraphrase)
    recs = []
    for r in manifest():
        src, img = r["source"], r["use_path"]
        if not src.startswith("synth"):
            continue
        p = DATA / img
        d = json.loads(p.with_name(p.name.replace("_aug", "")).with_suffix(".json").read_text(encoding="utf-8"))
        meta = {"source": src, "license": r["license"], "gen": {"backend": "template"}}
        if src == "synth_2d":
            recs.append({**t1_rec(src, d["id"], img, d["fields"]), **meta})
        elif d["view"] == "label":
            if d["label"]["visible"]:
                recs.append({**t1_rec(src, d["id"], img, d["label"]["fields"]), **meta})
        else:
            for t, fn in (("T2", t2_answer), ("T3", t3_answer)):
                id_ = f"{src}/{d['id']}/{t}"
                recs.append({"id": id_, "task": t, "image": img, "question": question(t, id_), "answer": fn(d),
                             "gt": {"damage": d["damage"]["class"], "severity": d["damage"]["severity"]}, **meta})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "synth.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in recs)
    print(f"synth: {len(recs)}", dict(Counter(x["task"] for x in recs)))


def paraphrase(n):
    """По n перефразов на задачу текстовым вызовом генератора; кэш — PARA_FILE (повторно не зовёт)."""
    llm = LLM(PARA_LLM)
    for t, qs in Q.items():
        if t in PARA:
            continue
        keep = " Слово ПОЛЯ — это список полей, сохрани его в каждом варианте буквально." if "{fields}" in qs[0] else ""
        text, _ = llm.chat(f"Перефразируй просьбу сотрудника пункта выдачи СДЭК к ассистенту {n} разными способами. "
                           "Каждый вариант — короткий (до 25 слов) прямой вопрос или просьба на «ты» или «вы», "
                           "ассистенту, который уже видит фото (не проси сфотографировать); смысл и все требования те же, ничего не добавляй и не теряй. "
                           "Без канцелярита и вежливых оборотов вроде «прошу», «не могли бы вы», «будем признательны»."
                           f"{keep} Верни только JSON: {{\"q\": [..]}}.\nПросьба: {qs[0].replace('{fields}', 'ПОЛЯ')}",
                           temperature=0.9)
        try:
            got = [s.strip().replace("ПОЛЯ", "{fields}") for s in parse_json(text)["q"] if isinstance(s, str)]
        except (ValueError, TypeError, KeyError):
            print(t, "не разобран ответ:", text[:200])
            continue
        # «содержимое» коробки по фото не видно — такие перефразы портят задачу T3
        PARA[t] = [s for s in got if ("{fields}" in s) == bool(keep) and "содержим" not in s.lower()][:n]
        print(t, PARA[t])
    OUT.mkdir(parents=True, exist_ok=True)
    PARA_FILE.write_text(json.dumps(PARA, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- реальные фото: генератор VLM ----------

WF = {"dent": "вмятина", "tear": "разрыв", "hole": "разрыв со сквозным отверстием"}


def hint(r):
    src, lab = r["source"], r["orig_label"]
    if src == "rf_wayfair":
        parts = list(dict.fromkeys(WF[t] for t in lab.split("+") if t in WF))
        what = ("коробка без повреждений (класс «целая», степень 0)" if lab == "intact"
                else "на коробке " + ", ".join(parts) if parts else "коробка повреждена, тип определи сам")
        return ("\nСнимок чёрно-белый: цвет коробки не называй и про чёрно-белый снимок не пиши. "
                f"Подсказка из разметки датасета (ей можно доверять): {what}.")
    if src == "gabriel8_cardboard":
        what = "картон без повреждений (класс «целая»)" if lab == "good" else "картон повреждён — тип, степень и место определи сам"
        return ("\nНа фото не собранная коробка, а развёртка (заготовка) из гофрокартона — так её и называй. "
                f"Подсказка из разметки датасета (ей можно доверять): {what}.")
    return ""


def label_ok(x):
    """T2 с меткой датасета (Wayfair, Gabriel8): класс в ответе обязан совпасть с меткой — проверка без модели,
    ловит то, что судья не видит (подмену класса). Прочие примеры → True."""
    lab = x.get("orig_label")
    if x["task"] != "T2" or x["source"] not in ("rf_wayfair", "gabriel8_cardboard"):
        return True
    m = re.match(r"Класс:(.*?)степень:", x["answer"])
    cls = set(re.findall(r"целая|вмятина|разрыв|намокание|вскрытие", m[1] if m else ""))
    if lab in ("intact", "good"):
        return cls == {"целая"}
    want = {WF[t].split()[0] for t in lab.split("+") if t in WF} if x["source"] == "rf_wayfair" else set()
    return bool(cls) and "целая" not in cls and want <= cls


def admit(x, j):
    """Решение об экспорте. Синтетика верна по построению, T2 Wayfair/Gabriel8 — по метке (label_ok): там судья
    не видит слабых повреждений на ч/б кропах и рендерах (Nemotron отклонил 89 из 150 T2 Wayfair, совпадающих с меткой),
    его вердикт сохраняется, но не отсеивает. Остальное (без эталона) — по судье."""
    gt = x["source"].startswith("synth") or (x["task"] == "T2" and x["source"] in ("rf_wayfair", "gabriel8_cardboard"))
    return label_ok(x) and (gt or j["pass"])


def crop_path(r):
    """Wayfair: коробка ~10% кадра на чёрном конвейере → кроп filter.crop_box в data/crops/ (он и идёт в датасет)."""
    out = DATA / "crops" / r["source"] / (Path(r["path"]).stem + ".jpg")
    if not out.exists():
        from filter import crop_box
        out.parent.mkdir(parents=True, exist_ok=True)
        crop_box(Image.open(DATA / r["use_path"]).convert("RGB")).save(out, quality=92)
    return out.relative_to(DATA).as_posix()


def wf_group(lab):
    t = set(lab.split("+"))
    return ("intact" if lab == "intact" else "dent+tear/hole" if "dent" in t and t & {"tear", "hole"}
            else "tear/hole" if t & {"tear", "hole"} else "dent" if "dent" in t else None)


def pick_pilot(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    out = []
    for src, n in PILOT.items():
        R, rs = random.Random(0), by[src]
        if src == "rf_wayfair":
            for g, k in WF_QUOTA.items():
                grp = [r for r in rs if wf_group(r["orig_label"]) == g]
                out += R.sample(grp, min(k, len(grp)))
        else:
            out += R.sample(rs, min(n, len(rs)))
    return out


def jobs_for(rows):
    """(строка манифеста, задача). Wayfair: T2 на каждом фото, T3 — на каждом 5-м (описания ч/б кропов однотипны)."""
    return [(r, t) for r in rows for t in TASKS[r["source"]]
            if not (r["source"] == "rf_wayfair" and t == "T3" and zlib.crc32(r["path"].encode()) % 5)]


SEV_N = {"нет": 0, "незначительное": 1, "умеренное": 2, "сильное": 3}


def check(task, text):
    """→ (нормализованный ответ, ошибка формата | None)."""
    text = re.sub(r"\n\s*\n+", "\n", text.replace("**", "")).strip()
    if task == "T1doc":
        try:
            j = parse_json(text)
        except ValueError:
            j = None
        if not isinstance(j, dict):
            return text, "json"
        return json.dumps({k: j.get(k) for k in DOC_KEYS}, ensure_ascii=False), None
    if task == "T2":
        head, _, act = text.partition("\n")
        head = re.sub(r"степень:\s*(нет|незначительное|умеренное|сильное)(\s*\(\d\))?",  # «степень: умеренное (2)»
                      lambda m: f"степень: {SEV_N[m[1].lower()]} ({m[1].lower()})", head, flags=re.I)
        text = f"{head}\n{act}" if act else head
        if act and not act.startswith("Черновик акта:"):  # частый сбой: второй абзац без подписи
            text = f"{head}\nЧерновик акта: {act.replace(chr(10), ' ')}"
        ok =re.match(r"Класс:.*степень:\s*[0-3].*место:", text) and "\nЧерновик акта:" in text
        return text, None if ok else "format"
    return text, None if len(text) > 40 and len(re.findall(r"[а-яё]", text, re.I)) > len(text) / 3 else "format"


def pool(fn, items, out_file, workers):
    """Параллельно fn(item) → dict | None, дописывая в out_file по мере готовности. → (n записано, n ошибок, секунд)."""
    lock, t0, ok, bad = threading.Lock(), time.time(), 0, 0
    with open(out_file, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(fn, items), 1):
            with lock:
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    ok += 1
                else:
                    bad += 1
            if i % 25 == 0:
                print(f"  {i}/{len(items)}  {time.time() - t0:.0f} с", flush=True)
    return ok, bad, time.time() - t0


def real(a):
    rows = [r for r in manifest() if r["source"] in TASKS]
    all_jobs = jobs_for(rows)
    jobs = jobs_for(pick_pilot(rows)) if a.pilot else all_jobs
    out = OUT / "real.jsonl"
    recs = read_jsonl(out)
    fixed = 0
    for x in recs:  # check() дорабатывался — переразбираем сохранённые ошибки формата по raw без новых вызовов
        if x.get("error") and not check(x["task"], x["raw"])[1]:
            x["answer"], fixed = check(x["task"], x.pop("raw"))[0], fixed + 1
            del x["error"]
    if fixed:
        out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
        print(f"переразобрано ошибок формата: {fixed}")
    done = {x["id"] for x in recs}
    todo = [(r, t) for r, t in jobs if f"{r['source']}/{Path(r['path']).stem}/{t}" not in done]
    print(f"real: заданий {len(jobs)}, уже готово {len(jobs) - len(todo)}, к запуску {min(len(todo), a.limit or len(todo))}")
    todo = todo[:a.limit or None]
    imgs = {id(r): crop_path(r) if r["source"] == "rf_wayfair" else r["use_path"] for r, _ in todo}  # кропы — до потоков
    llm = LLM(GEN)
    OUT.mkdir(parents=True, exist_ok=True)

    def one(job):
        r, t = job
        id_ = f"{r['source']}/{Path(r['path']).stem}/{t}"
        q = question(t, id_, DOC_KEYS if t == "T1doc" else None)
        try:
            text, info = llm.chat(f"{q}\n\n{FMT[t]}{hint(r)}", image=DATA / imgs[id(r)], system=SYS,
                                  max_side=1024 if t == "T1doc" else 768, max_tokens=900)
        except RuntimeError as e:
            print("  !", id_, str(e)[:200])
            return None  # не пишем — повторится при следующем запуске
        ans, err = check(t, text)
        rec = {"id": id_, "task": t, "image": imgs[id(r)], "question": q, "answer": ans, "source": r["source"],
               "license": r["license"], "orig_label": r["orig_label"], "gen": info}
        return {**rec, "error": err, "raw": text} if err else rec

    ok, bad, s = pool(one, todo, out, a.workers)
    recs = read_jsonl(out)
    calls = [x["gen"] for x in recs]
    if not calls:
        return
    cost, sec = sum(c["cost"] for c in calls), sum(c["s"] for c in calls)
    print(f"записано {ok}, сбоев API {bad}, {s:.0f} с стены; всего в real.jsonl {len(recs)}, "
          f"ошибок формата {sum(1 for x in recs if x.get('error'))}")
    print(f"генератор: {sec / len(calls):.1f} с/вызов, {cost / len(calls):.3f} {calls[0]['currency']}/вызов, "
          f"итого {cost:.2f} {calls[0]['currency']}")
    if ok and todo:
        rate = s / ok  # секунд стены на вызов при a.workers потоках
        print(f"полный прогон: {len(all_jobs)} вызовов ≈ {len(all_jobs) * rate / 3600:.1f} ч при {a.workers} потоках, "
              f"≈ {len(all_jobs) * cost / len(calls):.0f} {calls[0]['currency']} → python instruct.py real --workers {a.workers}")


# ---------- судья, CLIP, выборка для человека ----------

def examples():
    return [x for x in read_jsonl(OUT / "synth.jsonl") + read_jsonl(OUT / "real.jsonl") if not x.get("error")]


def judge(a):
    recs = examples()
    out = OUT / "judge.jsonl"
    done = {x["id"] for x in read_jsonl(out)}
    todo = [x for x in recs if x["id"] not in done][:a.limit or None]
    print(f"judge: примеров {len(recs)}, к оценке {len(todo)}")
    llm = LLM(a.judge)
    pool(lambda x: rate(llm, x, x["answer"]), todo, out, a.workers)
    clip(recs)
    stats(a)


def rate(llm, x, answer):
    p = JUDGE_PROMPT.format(task=TASK_RU[x["task"]], q=x["question"], a=answer)
    try:
        for _ in range(3):  # Ollama под нагрузкой временами отдаёт пустой ответ — повторяем
            text, info = llm.chat(p, image=DATA / x["image"], json_mode=True, temperature=0, max_tokens=400,
                                  max_side=1024 if x["task"].startswith("T1") else 768)
            if j := parse_json(text):
                break
        sc = {k: int(j[k]) for k in CRIT}
    except (RuntimeError, ValueError, TypeError, KeyError) as e:
        print("  !", x["id"], str(e)[:200])
        return None
    return {"id": x["id"], **sc, "comment": j.get("comment", ""), "pass": min(sc.values()) >= THRESH, "gen": info}


def neg(a):
    """Чувствительность судьи: 30 синтетических ответов (верных по построению) испорчены — класс T2, описание T3,
    поля T1 — и оцениваются вместе с исходными. Хороший судья отсеивает испорченные и пропускает исходные."""
    R, rs = random.Random(1), read_jsonl(OUT / "synth.jsonl")
    bad = []
    for x in R.sample([r for r in rs if r["task"] == "T2"], 10):
        cls = "разрыв" if "Класс: целая" in x["answer"] else "целая"
        bad.append((x, re.sub(r"Класс: [а-я]+", "Класс: " + cls, x["answer"], 1)))
    for x in R.sample([r for r in rs if r["task"] == "T3"], 10):
        bad.append((x, "Синяя крупная пластиковая коробка, заклеена красной лентой. Накладная отсутствует. "
                       "Видимых повреждений нет."))
    for x in R.sample([r for r in rs if r["task"] == "T1"], 10):
        g = dict(x["gt"])
        for k in R.sample([k for k, v in g.items() if isinstance(v, str)], 3):
            g[k] = g[k][::-1]
        bad.append((x, json.dumps(g, ensure_ascii=False)))
    llm = LLM(a.judge)
    with ThreadPoolExecutor(a.workers) as ex:
        rb = list(ex.map(lambda p: rate(llm, *p), bad))
        rg = list(ex.map(lambda p: rate(llm, p[0], p[0]["answer"]), bad))
    for (x, _), b, g in zip(bad, rb, rg):
        print(x["task"], x["id"], "испорч.", b and b["pass"], "исх.", g and g["pass"])
    print(f"{a.judge}: отсеяно испорченных {sum(1 for b in rb if b and not b['pass'])}/{len(rb)}, "
          f"ложно отсеяно исходных {sum(1 for g in rg if g and not g['pass'])}/{len(rg)}")


def clip(recs):
    """filter.pair_scores по первому абзацу ответа T2/T3 (T1 — JSON, CLIP о нём ничего не скажет). Кэш clip.json."""
    f = OUT / "clip.json"
    cache = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    todo = [x for x in recs if x["task"] in ("T2", "T3") and x["id"] not in cache]
    if todo:
        from filter import pair_scores
        sc = pair_scores([str(DATA / x["image"]) for x in todo], [x["answer"].split("\n")[0] for x in todo])
        cache.update({x["id"]: round(float(s), 4) for x, s in zip(todo, sc)})
        f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def group(x):
    return "synth" if x["source"].startswith("synth") else "real"


def stats(a=None):
    recs = read_jsonl(OUT / "synth.jsonl") + read_jsonl(OUT / "real.jsonl")
    J = {j["id"]: j for j in read_jsonl(OUT / "judge.jsonl")}
    rows = defaultdict(Counter)
    for x in recs:
        c = rows[(x["source"], x["task"])]
        c["n"] += 1
        c["format_err"] += bool(x.get("error"))
        if x["id"] in J:
            c["judged"] += 1
            c["pass"] += J[x["id"]]["pass"]
    print("\n| источник | задача | примеров | ош. формата | оценено судьёй | прошло | отсеяно |\n|---|---|---|---|---|---|---|")
    tot = Counter()
    for (s, t), c in sorted(rows.items()):
        tot.update(c)
        print(f"| {s} | {t} | {c['n']} | {c['format_err']} | {c['judged']} | {c['pass']} | "
              f"{1 - c['pass'] / c['judged']:.0%} |" if c["judged"] else f"| {s} | {t} | {c['n']} | {c['format_err']} | 0 | — | — |")
    if tot["judged"]:
        print(f"| **итого** | | {tot['n']} | {tot['format_err']} | {tot['judged']} | {tot['pass']} | "
              f"{1 - tot['pass'] / tot['judged']:.0%} |")
    for name, calls in (("генератор", [x["gen"] for x in recs if x["gen"].get("cost") is not None]),
                        ("судья", [j["gen"] for j in J.values()])):
        if calls:
            print(f"{name}: {len(calls)} вызовов, {sum(c['s'] for c in calls) / len(calls):.1f} с/вызов, "
                  f"{sum(c['cost'] for c in calls):.3f} {calls[0]['currency']} "
                  f"(токены {sum(c['tokens_in'] for c in calls)} вх / {sum(c['tokens_out'] for c in calls)} вых)")
    lab = [x for x in recs if x["task"] == "T2" and x["source"] in ("rf_wayfair", "gabriel8_cardboard")]
    print(f"сверка класса T2 с меткой датасета: {len(lab)} примеров, расхождений {sum(not label_ok(x) for x in lab)}")
    for name in ("gemini", "qwen7"):  # прежние судьи: Gemini 2.5 Flash (140), Qwen2.5-VL 7B локально (610)
        G = {j["id"]: j for j in read_jsonl(OUT / f"judge_{name}.jsonl")}
        both = [(G[i]["pass"], J[i]["pass"]) for i in G if i in J]
        if len(both) >= 5:
            from sklearn.metrics import cohen_kappa_score
            print(f"сверка судей ({name} vs {JUDGE}, n={len(both)}): совпадение pass/fail "
                  f"{sum(g == l for g, l in both) / len(both):.0%}, Cohen κ = {cohen_kappa_score(*zip(*both)):.2f}, "
                  f"отсеяно {name} {sum(not g for g, _ in both)}, {JUDGE} {sum(not l for _, l in both)}")
    cl = json.loads((OUT / "clip.json").read_text(encoding="utf-8")) if (OUT / "clip.json").exists() else {}
    both = [(cl[i], sum(J[i][k] for k in CRIT) / 4, J[i]["pass"]) for i in cl if i in J]
    if len(both) > 10:
        from scipy.stats import spearmanr
        r = spearmanr([b[0] for b in both], [b[1] for b in both])
        p, f = [b[0] for b in both if b[2]], [b[0] for b in both if not b[2]]
        print(f"CLIP (T2/T3, n={len(both)}): Spearman с ср. оценкой судьи ρ={r.statistic:.2f} (p={r.pvalue:.3f}); "
              f"ср. CLIP прошедших {sum(p) / max(len(p), 1):.3f}, отсеянных {sum(f) / max(len(f), 1):.3f}")


def review(a):
    """~5% оценённых судьёй, стратифицированно по (источник, задача), минимум 1 из страты."""
    J = {j["id"]: j for j in read_jsonl(OUT / "judge.jsonl")}
    by = defaultdict(list)
    for x in examples():
        if x["id"] in J:
            by[(x["source"], x["task"])].append(x)
    R, pick = random.Random(0), []
    for k, xs in sorted(by.items()):
        pick += R.sample(xs, max(1, math.ceil(len(xs) * a.frac)))
    cols = ["id", "source", "task", "image", "question", "answer", *[f"judge_{k}" for k in CRIT], "judge_pass",
            "judge_comment", "human_score", "human_pass", "human_comment"]
    with open(OUT / "review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for x in pick:
            j = J[x["id"]]
            w.writerow({**{k: x[k] for k in cols[:6]}, **{f"judge_{k}": j[k] for k in CRIT},
                        "judge_pass": int(j["pass"]), "judge_comment": j["comment"]})
    print(f"review.csv: {len(pick)} строк. Заполнить human_score (1–5, общая оценка) и human_pass (1/0), "
          f"затем python instruct.py agree")


def agree(a):
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score
    with open(OUT / "review.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["human_pass"].strip()]
    if len(rows) < 5:
        raise SystemExit(f"размечено {len(rows)} строк — нужно хотя бы 5")
    jp, hp = [int(r["judge_pass"]) for r in rows], [int(r["human_pass"]) for r in rows]
    print(f"размечено {len(rows)}: совпадение pass/fail {sum(x == y for x, y in zip(jp, hp)) / len(rows):.0%}, "
          f"Cohen κ = {cohen_kappa_score(jp, hp):.2f}")
    J, X = {j["id"]: j for j in read_jsonl(OUT / "judge.jsonl")}, {x["id"]: x for x in examples()}
    ap_ = [int(admit(X[r["id"]], J[r["id"]])) for r in rows]
    print(f"правило экспорта admit vs человек: совпадение {sum(x == y for x, y in zip(ap_, hp)) / len(rows):.0%}, "
          f"в экспорт {sum(ap_)}, из них человек отклонил {sum(a and not h for a, h in zip(ap_, hp))}; "
          f"отклонены судьёй, но годны по человеку {sum(not j and h for j, h in zip(jp, hp))}")
    sc =[(sum(int(r[f"judge_{k}"]) for k in CRIT) / 4, float(r["human_score"])) for r in rows if r["human_score"].strip()]
    if len(sc) >= 5:
        r = spearmanr([s[0] for s in sc], [s[1] for s in sc])
        print(f"Spearman (ср. оценка судьи vs human_score, n={len(sc)}): ρ = {r.statistic:.2f} (p={r.pvalue:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "real", "judge", "neg", "review", "agree", "stats"])
    ap.add_argument("--judge", default=JUDGE, help="judge/neg: бэкенд судьи из llm.BACKENDS")
    ap.add_argument("--pilot", action="store_true", help="real: пилотная выборка ~300 фото")
    ap.add_argument("--paraphrase", type=int, default=0, help="synth: перефразов вопроса на задачу (генератором)")
    ap.add_argument("--limit", type=int, default=0, help="не больше N вызовов за запуск (проверка)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frac", type=float, default=0.05, help="review: доля выборки")
    a = ap.parse_args()
    {"synth": synth, "real": real, "judge": judge, "neg": neg, "review": review, "agree": agree, "stats": stats}[a.cmd](a)
