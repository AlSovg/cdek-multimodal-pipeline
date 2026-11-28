"""Этап 4: QLoRA-дообучение Qwen2-VL-2B-Instruct на data/llava/*.json (свой цикл на transformers + peft).

python train.py real              # → runs/real/ (адаптер LoRA + log.json)
python train.py synth
python train.py real,synth        # → runs/real_synth/
python train.py real --nc         # + train_real_nc (Gabriel8, CC BY-NC) → runs/real_nc/

Гиперпараметры одинаковые для всех прогонов (HP). База — 4-bit NF4 (bitsandbytes), LoRA r=16 на всех линейных слоях
языковой модели (q/k/v/o/gate/up/down), визуальный энкодер заморожен. Лосс — только на токенах ответа.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
MODEL = "Qwen/Qwen2-VL-2B-Instruct"
MIN_PX, MAX_PX = 128 * 28 * 28, 512 * 28 * 28  # ≤512 визуальных токенов на картинку — влезть в 6 ГБ
HP = {"epochs": 2, "lr": 1e-4, "batch": 1, "grad_accum": 8, "r": 16, "alpha": 32, "dropout": 0.05, "seed": 0,
      "max_pixels": MAX_PX, "max_len": 1024}
FILES = {"real": "train_real", "synth": "train_synth", "nc": "train_real_nc"}


def load(adapter=None):
    """→ (model, processor): база в 4-bit (+ адаптер LoRA из runs/<name>, если задан). Общая для train и eval."""
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL, quantization_config=q, torch_dtype=torch.bfloat16,
                                                            device_map="cuda:0", attn_implementation="sdpa")
    proc = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PX, max_pixels=MAX_PX)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, RUNS / adapter)
    return model, proc


def messages(question, answer=None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question.replace("<image>\n", "")}]}]
    return m + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}] if answer is not None else m


def encode(proc, r):
    """LLaVA-запись → тензоры; labels = -100 везде, кроме ответа ассистента (и его <|im_end|>)."""
    conv = r["conversations"]
    text = proc.apply_chat_template(messages(conv[0]["value"], conv[1]["value"]), tokenize=False)
    enc = proc(text=[text], images=[Image.open(DATA / r["image"]).convert("RGB")], return_tensors="pt")
    ids = enc["input_ids"][0]
    start = (ids == proc.tokenizer.convert_tokens_to_ids("<|im_start|>")).nonzero()[-1].item() + 3  # «<|im_start|>assistant\n»
    labels = ids.clone()
    labels[:start] = -100
    enc["labels"] = labels[None]
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="real | synth | real,synth")
    ap.add_argument("--nc", action="store_true", help="добавить train_real_nc (CC BY-NC, только исследование)")
    ap.add_argument("--limit", type=int, default=0, help="первые N примеров (проба памяти)")
    a = ap.parse_args()
    parts = a.data.split(",") + (["nc"] if a.nc else [])
    name = "_".join(parts)
    rows = [r for p in parts for r in json.loads((DATA / "llava" / f"{FILES[p]}.json").read_text(encoding="utf-8"))]
    random.Random(HP["seed"]).shuffle(rows)
    rows = rows[:a.limit or None]

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    torch.manual_seed(HP["seed"])
    model, proc = load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    lcfg = LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"], task_type="CAUSAL_LM",
                      target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=HP["lr"], weight_decay=0.0)
    total = HP["epochs"] * len(rows) // HP["grad_accum"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)) *
                                              max(0.0, 1 - s / max(1, total)))  # warmup 10 % + линейный спад
    print(f"{name}: примеров {len(rows)}, шагов оптимизатора {total}, обучаемых параметров {trainable / 1e6:.1f} M")
    torch.cuda.reset_peak_memory_stats()
    model.train()
    log, t0, step, acc, skipped = [], time.time(), 0, [], 0
    for ep in range(HP["epochs"]):
        order = rows[:]
        random.Random(HP["seed"] + ep).shuffle(order)
        for i, r in enumerate(order, 1):
            enc = encode(proc, r)
            if enc["input_ids"].shape[1] > HP["max_len"]:
                skipped += 1
                continue
            enc = {k: v.to("cuda:0") for k, v in enc.items()}
            loss = model(**enc).loss
            (loss / HP["grad_accum"]).backward()
            acc.append(loss.item())
            if i % HP["grad_accum"] == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
                step += 1
                log.append({"step": step, "epoch": ep + i / len(order), "loss": sum(acc) / len(acc),
                            "lr": sched.get_last_lr()[0], "s": round(time.time() - t0, 1)})
                acc = []
                if step % 10 == 0:
                    print(f"  шаг {step}/{total} эпоха {log[-1]['epoch']:.2f} loss {log[-1]['loss']:.3f} "
                          f"{log[-1]['s']:.0f} с, VRAM пик {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ", flush=True)
    out = RUNS / name
    model.save_pretrained(out)
    info = {"name": name, "data": parts, "examples": len(rows), "skipped_long": skipped, "hp": HP, "model": MODEL,
            "trainable_M": round(trainable / 1e6, 1), "train_s": round(time.time() - t0),
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "log": log}
    (out / "log.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"готово: {out}, {info['train_s']} с, VRAM пик {info['vram_peak_gb']} ГБ, пропущено длинных {skipped}")


if __name__ == "__main__":
    main()
