"""Этап 4: замер базы и адаптеров LoRA на отложенном тесте data/llava/test.json → results/.

python eval.py                    # все прогоны: base + каждый runs/<name> с адаптером; затем отчёт
python eval.py base real          # только эти прогоны (+ отчёт)
python eval.py --report           # только отчёт по готовым предсказаниям
python eval.py --judge            # + судья T3 (instruct.rate, nvidia-nemotron), кэш results/judge_<run>.jsonl

Свои фото: положить в data/real/own/, заполнить gold.csv, затем
    python filter.py --resume && python export_llava.py && python eval.py
Предсказания возобновляемые (results/pred_<run>.jsonl): досчитываются только новые id теста.

Метрики: T1 — exact match и CER по полям, доля невалидного JSON; T2 — accuracy и macro-F1 класса, бинарная
(повреждена / целая), степень — где есть эталон, доля ответов в формате; T3 — CLIP-скор (filter.pair_scores),
судья 1–5 (опц.). Отдельно по источнику: rf_wayfair (реальные), synth_*, own (свои фото).
"""
import argparse
import csv
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")  # иначе sentence_transformers (CLIP) тянет TF/Keras 3 и падает
from export_llava import PRIO
from instruct import DATA, read_jsonl

ROOT = Path(__file__).parent
RES = ROOT / "results"
RUNS = ROOT / "runs"
TEST = DATA / "llava" / "test.json"
MAX_NEW = {"T1": 400, "T1doc": 200, "T2": 320, "T3": 220}
BATCH = 4
CLS_RE = "|".join(PRIO)


# ---------- генерация ----------

def generate(run):
    import torch
    from PIL import Image
    from train import load, messages
    test = json.loads(TEST.read_text(encoding="utf-8"))
    out = RES / f"pred_{run}.jsonl"
    done = {x["id"] for x in read_jsonl(out)}
    todo = [x for x in test if x["id"] not in done]
    print(f"{run}: тест {len(test)}, к генерации {len(todo)}")
    if not todo:
        return
    model, proc = load(None if run == "base" else run)
    model.eval()
    proc.tokenizer.padding_side = "left"
    RES.mkdir(exist_ok=True)
    todo.sort(key=lambda x: x["task"])  # батчи по задаче — один max_new_tokens
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        k = 0
        while k < len(todo):
            b = [x for x in todo[k:k + BATCH] if x["task"] == todo[k]["task"]]  # todo отсортирован: префикс одной задачи
            k += len(b)
            texts = [proc.apply_chat_template(messages(x["question"]), tokenize=False, add_generation_prompt=True) for x in b]
            enc = proc(text=texts, images=[Image.open(DATA / x["image"]).convert("RGB") for x in b], padding=True,
                       return_tensors="pt").to("cuda:0")
            t1 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW[b[0]["task"]], do_sample=False, temperature=None,
                                     top_p=None, top_k=None)
            preds = proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for x, p in zip(b, preds):
                f.write(json.dumps({"id": x["id"], "pred": p.strip(), "s": round((time.time() - t1) / len(b), 2)},
                                   ensure_ascii=False) + "\n")
            f.flush()
            if k % 40 < len(b):
                print(f"  {k}/{len(todo)}  {time.time() - t0:.0f} с, VRAM пик "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ", flush=True)
    del model
    torch.cuda.empty_cache()


# ---------- метрики ----------

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm(v):
    """Значение поля → сравнимая строка: числа как float, списки через x, строки без регистра и лишних пробелов."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return f"{float(v):g}"
    if isinstance(v, list):
        return "x".join(norm(i) for i in v)
    s = re.sub(r"\s+", " ", str(v)).strip().casefold().replace("ё", "е")
    try:
        return f"{float(s.replace(',', '.')):g}"
    except ValueError:
        return s


def t1_parse(pred):
    """→ dict | None (невалидный JSON). Обёртку ```json и текст вокруг снимаем, как llm.parse_json."""
    m = re.search(r"(?s)\{.*\}", pred)
    try:
        j = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    return j if isinstance(j, dict) else None


def t1_scores(gold, pred):
    """→ (валидный JSON, [(exact, cer) по полям gold])."""
    j = t1_parse(pred)
    out = []
    for k, g in gold.items():
        gs, ps = norm(g), norm((j or {}).get(k))
        out.append((gs == ps and j is not None, min(1.0, lev(ps, gs) / max(1, len(gs))) if j is not None else 1.0))
    return j is not None, out


def t2_parse(pred):
    """→ (основной класс | 'нет', степень | None, ответ в формате)."""
    m = re.search(r"Класс:(.*?)(?:степень|\n|$)", pred, re.I | re.S)
    cls = set(re.findall(CLS_RE, (m[1] if m else pred[:200]).lower()))
    sev = re.search(r"степень:\s*([0-3])", pred, re.I)
    fmt = bool(re.match(r"\s*Класс:.*степень:\s*[0-3].*место:", pred, re.S)) and "Черновик акта:" in pred
    return next((c for c in PRIO if c in cls), "нет"), int(sev[1]) if sev else None, fmt


def macro_f1(y, p):
    f = []
    for c in sorted(set(y)):
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp, fn = sum(b == c and a != c for a, b in zip(y, p)), sum(a == c and b != c for a, b in zip(y, p))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f) / len(f) if f else None


def ci(vals, n=1000):
    """95 % бутстреп-интервал среднего."""
    R = random.Random(0)
    m = sorted(sum(R.choices(vals, k=len(vals))) / len(vals) for _ in range(n))
    return m[int(n * .025)], m[int(n * .975)]


def grp(x):
    return "synth" if x["source"].startswith("synth") else "real" if x["source"] == "rf_wayfair" else x["source"]


def judge_t3(run, items, preds):
    """Судья 1–5 (instruct.rate) по T3; кэш results/judge_<run>.jsonl. Без ключа/кредитов — пропуск."""
    from instruct import JUDGE, rate
    from llm import LLM
    f = RES / f"judge_{run}.jsonl"
    have = {x["id"]: x for x in read_jsonl(f)}
    todo = [x for x in items if x["id"] not in have and x["id"] in preds]
    if todo:
        try:
            llm = LLM(JUDGE)
        except Exception as e:  # noqa: BLE001 — нет ключа: судья опционален
            print("судья недоступен:", e)
            return have
        with open(f, "a", encoding="utf-8") as fo:
            for x in todo:
                r = rate(llm, x, preds[x["id"]])
                if r:
                    have[x["id"]] = r
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    return have


def metrics(run, test, judge=False):
    """→ список строк {run, group, task, metric, value, n}."""
    preds = {x["id"]: x["pred"] for x in read_jsonl(RES / f"pred_{run}.jsonl")}
    rows, by = [], defaultdict(list)
    for x in test:
        if x["id"] in preds:
            by[(grp(x), x["task"])].append(x)
    add = lambda g, t, m, v, n, lo=None, hi=None: rows.append(
        {"run": run, "group": g, "task": t, "metric": m, "value": None if v is None else round(v, 4), "n": n,
         "ci_lo": None if lo is None else round(lo, 4), "ci_hi": None if hi is None else round(hi, 4)})
    for (g, t), xs in sorted(by.items()):
        P = [preds[x["id"]] for x in xs]
        if t == "T1":
            sc = [t1_scores(x["gold"], p) for x, p in zip(xs, P)]
            fields = [f for _, fs in sc for f in fs]
            add(g, t, "field_em", sum(e for e, _ in fields) / len(fields), len(fields), *ci([float(e) for e, _ in fields]))
            add(g, t, "field_cer", sum(c for _, c in fields) / len(fields), len(fields))
            add(g, t, "doc_all_fields", sum(all(e for e, _ in fs) for _, fs in sc) / len(sc), len(sc))
            add(g, t, "invalid_json", sum(not v for v, _ in sc) / len(sc), len(sc))
        elif t == "T2":
            pr = [t2_parse(p) for p in P]
            y = [p[0] if p[0] in x["gold"]["classes"] else x["gold"]["class"] for x, p in zip(xs, pr)]  # засчитываем любой из классов метки
            hit = [float(a == p[0]) for a, p in zip(y, pr)]
            add(g, t, "acc", sum(hit) / len(hit), len(hit), *ci(hit))
            add(g, t, "macro_f1", macro_f1(y, [p[0] for p in pr]), len(hit))
            dmg = [float((x["gold"]["class"] == "целая") == (p[0] == "целая")) for x, p in zip(xs, pr)]
            add(g, t, "binary_acc", sum(dmg) / len(dmg), len(dmg))
            sv = [(x["gold"]["severity"], p[1]) for x, p in zip(xs, pr) if x["gold"]["severity"] is not None]
            if sv:
                add(g, t, "severity_acc", sum(a == b for a, b in sv) / len(sv), len(sv))
            add(g, t, "format_ok", sum(p[2] for p in pr) / len(pr), len(pr))
            add(g, t, "no_class", sum(p[0] == "нет" for p in pr) / len(pr), len(pr))
        elif t == "T3":
            from filter import pair_scores
            s = pair_scores([str(DATA / x["image"]) for x in xs], P)
            add(g, t, "clip", float(s.mean()), len(xs))
            if judge:
                J = judge_t3(run, xs, preds)
                js = [sum(J[x["id"]][k] for k in ("image", "correct", "russian", "useful")) / 4 for x in xs if x["id"] in J]
                if js:
                    add(g, t, "judge_mean", sum(js) / len(js), len(js))
                    add(g, t, "judge_pass", sum(J[x["id"]]["pass"] for x in xs if x["id"] in J) / len(js), len(js))
    return rows


def delta(test, a, b, g, t, metric_fn):
    """Парная разница b − a на одном тесте + 95 % бутстреп-интервал."""
    pa, pb = ({x["id"]: x["pred"] for x in read_jsonl(RES / f"pred_{r}.jsonl")} for r in (a, b))
    xs = [x for x in test if grp(x) == g and x["task"] == t and x["id"] in pa and x["id"] in pb]
    d = [metric_fn(x, pb[x["id"]]) - metric_fn(x, pa[x["id"]]) for x in xs]
    return (sum(d) / len(d), *ci(d), len(d)) if d else None


def t2_hit(x, p):
    c = t2_parse(p)[0]
    return float(c in x["gold"]["classes"])


def t1_em(x, p):
    fs = t1_scores(x["gold"], p)[1]
    return sum(e for e, _ in fs) / len(fs)


ORDER = ["base", "real", "synth", "real_synth", "real_nc", "real_synth_nc"]
NAMES = {"base": "база (без дообучения)", "real": "LoRA: только real", "synth": "LoRA: только synth",
         "real_synth": "LoRA: real + synth", "real_nc": "LoRA: real + NC", "real_synth_nc": "LoRA: real + synth + NC"}


def report(runs, judge):
    test = json.loads(TEST.read_text(encoding="utf-8"))
    rows = [r for run in runs for r in metrics(run, test, judge)]
    with open(RES / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    V = {(r["run"], r["group"], r["task"], r["metric"]): r for r in rows}
    cols = [("real", "T2", "acc", "T2 real acc"), ("real", "T2", "macro_f1", "T2 real F1"),
            ("real", "T2", "binary_acc", "T2 real повр./целая"), ("synth", "T2", "acc", "T2 synth acc"),
            ("synth", "T2", "severity_acc", "T2 synth степень"), ("synth", "T1", "field_em", "T1 EM"),
            ("synth", "T1", "field_cer", "T1 CER"), ("synth", "T1", "invalid_json", "T1 невалид. JSON"),
            ("real", "T2", "format_ok", "T2 формат"), ("real", "T3", "clip", "T3 CLIP real"),
            ("synth", "T3", "clip", "T3 CLIP synth"), ("real", "T3", "judge_mean", "T3 судья real"),
            ("synth", "T3", "judge_mean", "T3 судья synth")]
    cols += [("own", t, m, f"{t} own {m}") for t, m in (("T1", "field_em"), ("T1", "field_cer"), ("T2", "acc"),
                                                         ("T2", "severity_acc"), ("T3", "clip"))]
    cols = [c for c in cols if any(k[1:] == c[:3] for k in V)]
    fmt = lambda r: "—" if r is None or r["value"] is None else f"{r['value']:.3f}" + (
        f" [{r['ci_lo']:.2f}–{r['ci_hi']:.2f}]" if r.get("ci_lo") is not None else "")
    tab = ["| прогон | " + " | ".join(c[3] for c in cols) + " | обучение, мин | VRAM пик, ГБ |",
           "|---|" + "---|" * (len(cols) + 2)]
    for run in runs:
        lg = json.loads((RUNS / run / "log.json").read_text(encoding="utf-8")) if (RUNS / run / "log.json").exists() else {}
        tr = f"{lg['train_s'] / 60:.0f} | {lg['vram_peak_gb']}" if lg else "— | —"
        tab.append(f"| {NAMES.get(run, run)} | " + " | ".join(fmt(V.get((run, *c[:3]))) for c in cols) + f" | {tr} |")
    ns = {(g, t): max(r["n"] for r in rows if (r["group"], r["task"]) == (g, t) and r["metric"] in ("acc", "field_em", "clip"))
          for g, t in {(r["group"], r["task"]) for r in rows}}
    deltas = []
    for a, b in (("real", "real_synth"), ("base", "synth"), ("base", "real")):
        if a in runs and b in runs:
            for g, t, fn, m in (("real", "T2", t2_hit, "T2 real acc"), ("synth", "T1", t1_em, "T1 EM (synth)"),
                                ("own", "T2", t2_hit, "T2 own acc"), ("own", "T1", t1_em, "T1 EM (own)")):
                d = delta(test, a, b, g, t, fn)
                if d:
                    deltas.append(f"| {NAMES[b]} − {NAMES[a]} | {m} | {d[0]:+.3f} | [{d[1]:+.3f}; {d[2]:+.3f}] | {d[3]} |")
    maj = {g: sum("целая" in x["gold"]["classes"] for x in xs) / len(xs) for g in ("real", "synth", "own")
           if (xs := [x for x in test if x["task"] == "T2" and grp(x) == g])}
    md = (["# Этап 4 — результаты QLoRA (генерируется `eval.py --report`)", "",
           "Тест — `data/llava/test.json` (в обучение не входит), объёмы: " +
           ", ".join(f"{g} {t} {n}" + (" полей" if t == "T1" else "") for (g, t), n in sorted(ns.items())) + ". В квадратных скобках — 95 % бутстреп-интервал. Планка «всегда целая» для T2 acc: " +
           ", ".join(f"{g} {v:.3f}" for g, v in maj.items()) + ".",
           "", *tab, "", "## Вклад синтетики (парная разница на одних и тех же тестовых примерах)", "",
           "| сравнение | метрика | Δ | 95 % ДИ | n |", "|---|---|---|---|---|", *deltas, "",
           "Метрики: T1 EM/CER — по полям (CER ограничен 1 на поле); T2 acc — основной класс ответа совпал с одним из "
           "классов метки; F1 — macro по классам метки; «повр./целая» — бинарная точность; формат — `Класс: …; степень: …; "
           "место: …` + `Черновик акта:`; T3 CLIP — косинус CLIP ViT-B/32 картинка–описание (текст обрезается до 128 токенов). "
           "Все метрики по прогонам и группам — `results/metrics.csv`."])
    (RES / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    plot(runs, V)


def plot(runs, V):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [("real", "T2", "acc", "T2 real: acc"), ("real", "T2", "macro_f1", "T2 real: macro-F1"),
          ("synth", "T2", "acc", "T2 synth: acc"), ("synth", "T1", "field_em", "T1 synth: EM полей")]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(runs)
    for i, run in enumerate(runs):
        vals = [(V.get((run, g, t, m)) or {}).get("value") or 0 for g, t, m, _ in ms]
        ax.bar([k + i * w for k in range(len(ms))], vals, w, label=NAMES.get(run, run))
    ax.set_xticks([k + w * (len(runs) - 1) / 2 for k in range(len(ms))], [m[3] for m in ms])
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(RES / "metrics.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="base и/или имена runs/<name>; по умолчанию — все")
    ap.add_argument("--report", action="store_true", help="только отчёт по готовым предсказаниям")
    ap.add_argument("--judge", action="store_true", help="судья T3 (instruct.rate, NVIDIA API)")
    a = ap.parse_args()
    found = ["base"] + [p.parent.name for p in RUNS.glob("*/adapter_config.json")]
    runs = sorted(a.runs or found, key=lambda r: ORDER.index(r) if r in ORDER else 99)
    RES.mkdir(exist_ok=True)
    if not a.report:
        for run in runs:
            generate(run)
    report([r for r in runs if (RES / f"pred_{r}.jsonl").exists()], a.judge)


if __name__ == "__main__":
    assert lev("кот", "кит") == 1 and norm(" Иван  Ё ") == "иван е" and norm("8,6") == norm(8.6) == "8.6"
    assert t2_parse("Класс: вмятина, разрыв; степень: 2 (умеренное); место: угол.\nЧерновик акта: …") == ("разрыв", 2, True)
    assert t1_scores({"a": 1, "b": None}, '```json\n{"a": 1.0, "b": null}\n```') == (True, [(True, 0.0), (True, 0.0)])
    main()
