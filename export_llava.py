"""Этап 3: прошедшие судью примеры → LLaVA/ShareGPT JSON + самопроверка + DATASET_CARD.md.

python export_llava.py           # → data/llava/train_synth.json, train_real.json, train_real_nc.json, data/dataset_info.json
python export_llava.py --qwen    # + прогон через AutoProcessor Qwen/Qwen2-VL-2B-Instruct (качает только файлы процессора)

Этап 4: отложенный тест → data/llava/test.json (в train не попадает): Wayfair из сплита источника test, каждая 5-я
сцена синтетики (held_out), свои фото data/real/own/ + gold.csv (после python filter.py). Формат — eval.py.

Запись: {"id", "image": путь от data/, "conversations": [{"from": "human", "value": "<image>\\n…"}, {"from": "gpt", …}]}.
Это и LLaVA-формат, и sharegpt LLaMA-Factory (dataset_dir=data, columns messages=conversations, images=image).
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from instruct import (CRIT, DATA, DOC_KEYS, FMT, GEN, JUDGE, OUT, THRESH, admit, crop_path, group, jobs_for, label_ok,
                      question, read_jsonl)

LL = DATA / "llava"
FILES = {"train_synth": "синтетика (рендер BlenderProc, 2D-накладные), ответы по шаблонам из gt",
         "train_real": "реальные фото, ответы генератора VLM",
         "train_real_nc": "реальные фото под NC-лицензией (только исследование)"}


WF_TEST = {x["id"] for x in read_jsonl(DATA / "real" / "wayfair_list.jsonl") if x["split"] == "test"}
CLS_RU = {"intact": "целая", "dent": "вмятина", "tear": "разрыв", "hole": "разрыв", "wet": "намокание", "opened": "вскрытие"}
PRIO = ["вскрытие", "разрыв", "намокание", "вмятина", "целая"]  # основной класс при нескольких — самый тяжёлый


def held_out(id_):
    """Тест, не train: Wayfair из сплита источника test; синтетика — каждая 5-я сцена (T1/T2/T3 одной сцены вместе)."""
    src, stem = id_.split("/")[:2]
    return stem in WF_TEST if src == "rf_wayfair" else src.startswith("synth") and int(stem[:6]) % 5 == 0


def gold_cls(labels):
    """{'dent', 'tear', …} → (основной класс, все классы) по-русски; неизвестные метки (small) не считаются."""
    ru = {CLS_RU[t] for t in labels if t in CLS_RU} or {"целая"}
    return next(c for c in PRIO if c in ru), sorted(ru)


def test_rows(recs):
    """Отложенный тест: {id, task, image, question (+ FMT), gold, source, ref?}. gold: T1 — поля; T2 — class/classes/severity."""
    q = lambda t, id_, f=None: question(t, id_, f) + ("\n\n" + FMT[t] if t in FMT else "")
    out = []
    for x in recs:  # синтетика: те же вопросы, gt — эталон, ответ шаблона — ref для судьи T3
        if x["source"].startswith("synth") and held_out(x["id"]):
            g = x["gt"] if x["task"] == "T1" else dict(zip(("class", "classes"), gold_cls([x["gt"]["damage"]])),
                                                         severity=x["gt"]["severity"])
            out.append({"id": x["id"], "task": x["task"], "image": x["image"], "question": q(x["task"], x["id"],
                        list(x["gt"]) if x["task"] == "T1" else None), "gold": g, "source": x["source"], "ref": x["answer"]})
    M = read_jsonl(DATA / "manifest.jsonl")
    wf = [r for r in M if r["keep"] and r["source"] == "rf_wayfair" and Path(r["path"]).stem in WF_TEST]
    for r, t in jobs_for(wf):  # T2 — все, T3 — каждое 5-е, как в train
        id_ = f"rf_wayfair/{Path(r['path']).stem}/{t}"
        c, cs = gold_cls(r["orig_label"].split("+"))
        out.append({"id": id_, "task": t, "image": crop_path(r), "question": q(t, id_),
                    "gold": {"class": c, "classes": cs, "severity": None} if t == "T2" else {}, "source": "rf_wayfair"})
    own = DATA / "real" / "own"
    gold = {}
    if (own / "gold.csv").exists():
        with open(own / "gold.csv", encoding="utf-8-sig", newline="") as f:
            gold = {g["file"]: g for g in csv.DictReader(f)}
    for r in M:
        if r["source"] != "own" or not r["keep"] or Path(r["path"]).name not in gold:
            continue
        g, stem = gold[Path(r["path"]).name], Path(r["path"]).stem
        c, cs = gold_cls([g["class"].strip()])
        base = {"image": r["use_path"], "source": "own"}
        out.append({**base, "id": f"own/{stem}/T2", "task": "T2", "question": q("T2", f"own/{stem}/T2"),
                    "gold": {"class": c, "classes": cs, "severity": int(g["severity"] or 0)}})
        out.append({**base, "id": f"own/{stem}/T3", "task": "T3", "question": q("T3", f"own/{stem}/T3"), "gold": {}})
        lj = DATA / "labels_own" / f"{g['waybill_id'].strip().zfill(6)}.json"
        if g["waybill_id"].strip() and lj.exists():
            fields = json.loads(lj.read_text(encoding="utf-8"))["fields"]
            out.append({**base, "id": f"own/{stem}/T1", "task": "T1", "question": q("T1", f"own/{stem}/T1", list(fields)),
                        "gold": fields})
    return out


def split_of(x):
    return "train_synth" if x["source"].startswith("synth") else "train_real_nc" if "NC" in x["license"] else "train_real"


def to_llava(x):
    return {"id": x["id"], "image": x["image"],
            "conversations": [{"from": "human", "value": "<image>\n" + x["question"]},
                              {"from": "gpt", "value": x["answer"]}]}


def selfcheck(splits, src):
    """→ список ошибок. src: id → исходная запись (для сверки T1 с gt)."""
    errs, ids = [], Counter()
    for name, rows in splits.items():
        for r in rows:
            i, conv = r["id"], r["conversations"]
            ids[i] += 1
            if not (DATA / r["image"]).is_file():
                errs.append(f"{name} {i}: нет картинки {r['image']}")
            if sum(c["value"].count("<image>") for c in conv) != 1 or not conv[0]["value"].startswith("<image>\n"):
                errs.append(f"{name} {i}: <image> не ровно один в начале первой реплики")
            if len(conv) % 2 or [c["from"] for c in conv] != ["human", "gpt"] * (len(conv) // 2):
                errs.append(f"{name} {i}: роли не чередуются human/gpt")
            if any(not c["value"].strip() for c in conv):
                errs.append(f"{name} {i}: пустая реплика")
            x, ans = src[i], conv[-1]["value"]
            if x["task"] in ("T1", "T1doc"):
                try:
                    j = json.loads(ans)
                except ValueError:
                    errs.append(f"{name} {i}: ответ {x['task']} не JSON")
                    continue
                if x["task"] == "T1" and j != x["gt"]:
                    errs.append(f"{name} {i}: JSON T1 не совпадает с gt")
                if x["task"] == "T1doc" and list(j) != DOC_KEYS:
                    errs.append(f"{name} {i}: ключи T1doc {list(j)}")
    errs += [f"id повторяется: {i}" for i, n in ids.items() if n > 1]
    return errs


def qwen_check(splits, src, n=3):
    """Как это увидит Qwen2-VL-2B: chat template + процессор на n примерах каждой задачи; длины в токенах."""
    from PIL import Image
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct", min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)
    lines, seen = [], Counter()
    for name, rows in splits.items():
        for r in rows:
            t = src[r["id"]]["task"]
            if seen[(name, t)] >= n:
                continue
            seen[(name, t)] += 1
            msgs = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": r["conversations"][0]["value"].replace("<image>\n", "")}]},
                    {"role": "assistant", "content": [{"type": "text", "text": r["conversations"][1]["value"]}]}]
            text = proc.apply_chat_template(msgs, tokenize=False)
            enc = proc(text=[text], images=[Image.open(DATA / r["image"]).convert("RGB")], return_tensors="pt")
            n_img = int((enc["input_ids"][0] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
            lines.append(f"{name} {t} {r['id']}: токенов {enc['input_ids'].shape[1]} (из них картинка {n_img}), "
                         f"pixel_values {tuple(enc['pixel_values'].shape)}")
    return lines


def card(splits, src, J, recs, errs, qwen, test):
    by = defaultdict(Counter)
    for name, rows in splits.items():
        for r in rows:
            x = src[r["id"]]
            by[(name, x["source"], x["license"])][x["task"]] += 1
    tasks = sorted({src[r["id"]]["task"] for rows in splits.values() for r in rows})
    tab = "\n".join(f"| {n} | {s} | {lic} | " + " | ".join(str(c[t]) for t in tasks) + f" | {sum(c.values())} |"
                    for (n, s, lic), c in sorted(by.items()))
    gen = [x["gen"] for x in recs if x["gen"].get("cost") is not None]
    jud = [J[x["id"]]["gen"] for x in recs if x["id"] in J]
    judged = [x for x in recs if x["id"] in J]
    fails = Counter(group(x) for x in judged if not J[x["id"]]["pass"])
    tot = Counter(group(x) for x in judged)
    fmt_err = sum(1 for x in recs if x.get("error"))
    money = lambda cs: f"{sum(c['cost'] for c in cs):.2f} {cs[0]['currency']}" if cs else "—"
    rate = lambda g: f"{fails[g]}/{tot[g]} ({fails[g] / tot[g]:.0%})" if tot[g] else "—"
    return f"""# Карточка датасета: мультимодальные инструкции СДЭК (пилот этапа 3)

Обучающие пары «изображение + вопрос → ответ» на русском для дообучения компактной VLM (целевая — Qwen2-VL-2B)
под задачи пункта выдачи СДЭК. Сгенерировано `export_llava.py`; все цифры ниже — из текущих файлов.

## Задачи

| код | что на входе | ответ |
|---|---|---|
| T1 | накладная СДЭК (синтетика) | JSON с запрошенными полями; отсутствующее — null |
| T1doc | чек / счёт (CORD, invoices) | JSON `{", ".join(DOC_KEYS)}`; нечитаемое — null, ПДн не выписываются |
| T2 | коробка / развёртка | `Класс: …; степень: 0–3 (…); место: ….` + `Черновик акта: …` |
| T3 | коробка | описание 2–4 предложения: упаковка, цвет, размер, скотч, маркировка, повреждения |

## Файлы

`data/dataset_info.json` + `data/llava/*.json` (пути картинок — от `data/`):

{chr(10).join(f"- `llava/{n}.json` — {len(splits[n])} примеров: {d}" for n, d in FILES.items())}

## Состав по источникам и лицензиям

| файл | источник | лицензия | {" | ".join(tasks)} | всего |
|---|---|---|{"---|" * len(tasks)}---|
{tab}

**NC отдельно.** `train_real_nc.json` — Gabriel8 cardboard, CC BY-NC-SA 4.0: только исследование, при коммерческом
использовании файл исключается. `package_seg` (лицензия не указана) и `kaggle_warehouse` (сцены со многими коробками)
в датасет не входят. Тексты ответов на реальных фото сгенерированы через Yandex AI Studio ({GEN}) — действуют условия
сервиса; синтетика и шаблонные ответы — собственные. ПДн на реальных фото замазаны на этапе 2, в синтетике фейковые.

## Как получено

1. **Синтетика** (этап 1) → ответы по шаблонам из gt, без VLM: T1 — поля накладной (половина вопросов — на 3–6 полей),
   T2/T3 — из разметки сцены (класс, степень, место, цвет, скотч, маркировка, сторона накладной).
2. **Реальные фото** (этап 2, `keep`) → генератор `{GEN}` с системной ролью сотрудника ПВЗ, требованием формата
   и подсказкой из разметки (Wayfair: метка повреждения, кроп коробки; Gabriel8: развёртка, good/bad).
   Размытое и нечитаемое не восстанавливается (null / «не видна»).
3. **Вопросы**: пул шаблонов на задачу + перефразы (Alice AI LLM, кэш `data/instruct/paraphrases.json`), выбор
   детерминирован по id.
4. **Проверка формата** регэкспом/JSON-парсером: ошибок формата {fmt_err} (не экспортируются).
5. **Судья** `{JUDGE}` (Nemotron 3.5 Super VL 120B, NVIDIA API Catalog, без reasoning — другое семейство, чем
   генератор). Чувствительность (`python instruct.py neg`): из 30 намеренно испорченных синтетических ответов
   отсеивает 28, из 30 верных ложно отсеивает 3 (2 T2, 1 T3). Для сравнения: Llama 3.2 90B Vision 10/30, Qwen2.5-VL 7B
   локально 9/30, Gemma 3 4B 0/30. Оценки 1–5 по {", ".join(CRIT)}; судья пропускает при min ≥ {THRESH}.
   Отклонено судьёй: синтетика {rate("synth")}, реальные {rate("real")}. Прежние оценки (Qwen2.5-VL 7B — 610,
   Gemini 2.5 Flash — 144) — `data/instruct/judge_qwen7.jsonl`, `judge_gemini.jsonl`, сверка в `instruct.py stats`.
   Доп. сигнал — CLIP-скор (`filter.pair_scores`) первого абзаца ответа T2/T3, `data/instruct/clip.json`.
6. **Сверка с меткой** (`instruct.label_ok`, без модели): класс T2 Wayfair и Gabriel8 должен совпасть с меткой
   датасета (intact/good → «целая», dent → «вмятина», tear/hole → «разрыв»). Расхождений:
   {sum(1 for x in recs if not label_ok(x))} (не экспортируются).
   **Правило экспорта** (`instruct.admit`): где есть эталон — синтетика (ответ по построению) и T2 Wayfair/Gabriel8
   (класс по метке) — решает эталон, вердикт судьи сохраняется, но не отсеивает: на ч/б кропах и рендерах судья не
   видит слабых повреждений и отклонял ответы, совпадающие с меткой (Wayfair intact 24/50, damaged 65/100).
   Остальное (Kaggle cardboard, Parcel2d, T3 Wayfair, T1doc) — по судье. Оставлено вопреки судье:
   {sum(1 for x in recs if x["id"] in J and not J[x["id"]]["pass"] and admit(x, J[x["id"]]))}.
7. **Ручная проверка**: ~5 % стратифицированно в `data/instruct/review.csv`, согласие — `python instruct.py agree`. Пилот, 34 строки: человек пропустил 33; судья vs человек 85 %, κ = 0,25 (5 из 6 отклонений судьи человек счёл ошибкой судьи); правило экспорта vs человек 33/34.

Стоимость: генератор {len(gen)} вызовов, {money(gen)}; судья {len(jud)} вызовов, {money(jud)}.

## Загрузка

**LLaMA-Factory** (sharegpt): `dataset_dir: data`, `dataset: cdek_synth,cdek_real` (+ `cdek_real_nc` для
исследования), `template: qwen2_vl`, `model_name_or_path: Qwen/Qwen2-VL-2B-Instruct`. Описание датасетов —
`data/dataset_info.json` (`formatting: sharegpt`, `columns: messages=conversations, images=image`,
теги `from/value/human/gpt`); `media_dir` по умолчанию = `dataset_dir`, поэтому пути от `data/` резолвятся.

**Свой коллатор** (transformers): реплику `human` без `<image>\\n` → `{{"role": "user", "content": [{{"type": "image"}},
{{"type": "text", "text": …}}]}}`, `gpt` → `assistant`; `AutoProcessor.apply_chat_template` + `processor(text, images)`;
лосс — только на токенах ответа. Проверено `python export_llava.py --qwen`:

{chr(10).join("- " + l for l in qwen) if qwen else "- (не запускалось)"}

## Отложенный тест (этап 4)

`llava/test.json` — {len(test)} примеров, в train не входят (`held_out`): {", ".join(f"{k} {v}" for k, v in
sorted(Counter(f"{x['source']} {x['task']}" for x in test).items()))}. Wayfair — сплит источника `test` (метка класса —
эталон T2, степени нет), синтетика — каждая 5-я сцена (эталон — gt), свои фото — `data/real/own/gold.csv`. К вопросу
T2/T3 добавлено требование формата, чтобы базовая модель без дообучения отвечала в том же виде. Замер — `eval.py`.

## Самопроверка

Картинка существует; `<image>` ровно один и в начале первой реплики; роли чередуются human/gpt; пустых реплик нет;
id уникальны; JSON T1 совпадает с gt (синтетика), JSON T1doc парсится с ключами {DOC_KEYS}.
Результат: {"ошибок нет" if not errs else f"ошибок {len(errs)} — см. data/llava/selfcheck_log.txt"}.

## Ограничения

- Пилот: ~300 реальных фото из ~2,8 тыс. keep; команда полного прогона — README, «Этап 3».
- Wayfair — чёрно-белые кропы с конвейера, цвет в ответах не называется; Gabriel8 — развёртки, а не коробки.
- Ответы на реальных фото — генерация VLM. В T2 Wayfair/Gabriel8 класс сверен с меткой, но степень и место
  повреждения проверены только судьёй, который на ч/б кропах слаб (см. п. 6); Gabriel8 bad — тип повреждения
  определяла сама VLM.
- Синтетические T2/T3 однотипны по формулировкам (шаблоны).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", action="store_true", help="проверить на процессоре Qwen2-VL-2B")
    a = ap.parse_args()
    recs = read_jsonl(OUT / "synth.jsonl") + read_jsonl(OUT / "real.jsonl")
    J = {j["id"]: j for j in read_jsonl(OUT / "judge.jsonl")}
    src = {x["id"]: x for x in recs}
    keep = [x for x in recs if not x.get("error") and x["id"] in J and admit(x, J[x["id"]]) and not held_out(x["id"])]
    splits = {n: [] for n in FILES}
    for x in keep:
        splits[split_of(x)].append(to_llava(x))
    LL.mkdir(parents=True, exist_ok=True)
    for n, rows in splits.items():
        (LL / f"{n}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    info = {f"cdek_{n[6:]}": {"file_name": f"llava/{n}.json", "formatting": "sharegpt",
                              "columns": {"messages": "conversations", "images": "image"},
                              "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human",
                                       "assistant_tag": "gpt"}} for n in FILES}
    (DATA / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    test = test_rows(recs)
    (LL / "test.json").write_text(json.dumps(test, ensure_ascii=False, indent=1), encoding="utf-8")
    errs = selfcheck(splits, src)
    errs += [f"test {x['id']}: нет картинки" for x in test if not (DATA / x["image"]).is_file()]
    qwen = qwen_check(splits, src) if a.qwen else []
    log = [f"всего записей {len(recs)}, к экспорту (instruct.admit: эталон или pass судьи) {len(keep)}, "
           f"не прошли судью, но оставлены по эталону "
           f"{sum(1 for x in keep if not J[x['id']]['pass'])}, "
           f"класс расходится с меткой {sum(1 for x in recs if not label_ok(x))}, не оценено судьёй "
           f"{sum(1 for x in recs if x['id'] not in J and not x.get('error'))}",
           *[f"{n}: {len(r)}" for n, r in splits.items()],
           f"test (отложен, в train нет): {len(test)} " + str(dict(Counter(f"{x['source']} {x['task']}" for x in test))), *qwen,
           f"самопроверка: {'OK' if not errs else f'{len(errs)} ошибок'}", *errs]
    (LL / "selfcheck_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    (LL / "DATASET_CARD.md").write_text(card(splits, src, J, recs, errs, qwen, test), encoding="utf-8")
    print("\n".join(log[:30]))
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
