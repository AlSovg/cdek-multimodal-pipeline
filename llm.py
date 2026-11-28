"""Один OpenAI-совместимый клиент (/v1/chat/completions) для генератора и судьи.

python llm.py yandex-qwen data/render/000004_overview.png "Что на фото?"   # проверка бэкенда

Бэкенд = base_url + модель + имя env-переменной ключа (+ необязательный .env-файл). Пресеты — в BACKENDS,
свой можно добавить там же. Картинка уходит base64 data URL в content[{"type": "image_url"}].
"""
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

LOCAL_ENV = Path(__file__).parent / ".env"  # секреты этапа 3, заполняет пользователь
BACKENDS = {
    # Qwen3.6 35B-A3B — единственная VLM в AI Studio (26.10.2026). Мышление по умолчанию включено → выключаем.
    "yandex-qwen": {"base_url": "https://ai.api.cloud.yandex.net/v1", "model": "gpt://{YANDEX_CLOUD_FOLDER}/qwen3.6-35b-a3b",
                    "key_env": "LLM_API_KEY", "project_env": "YANDEX_CLOUD_FOLDER",
                    "base_url_env": "LLM_BASE_URL", "model_env": "LLM_MODEL",  # если заданы — важнее пресета
                    "extra": {"chat_template_kwargs": {"enable_thinking": False}},
                    "price_in": 200, "price_out": 300, "currency": "RUB"},  # за 1M токенов, прайс AI Studio с НДС
    "yandex-alice": {"base_url": "https://ai.api.cloud.yandex.net/v1", "model": "gpt://{YANDEX_CLOUD_FOLDER}/aliceai-llm",
                     "key_env": "LLM_API_KEY", "project_env": "YANDEX_CLOUD_FOLDER",
                     "price_in": 500, "price_out": 1200, "currency": "RUB"},  # только текст (перефраз)
    "openrouter-gemini": {"base_url": "https://openrouter.ai/api/v1", "model": "google/gemini-2.5-flash",
                          "key_env": "OPENROUTER_API_KEY", "extra": {"reasoning": {"max_tokens": 0}},
                          "price_in": 0.30, "price_out": 2.50, "currency": "USD"},
    "openrouter-qwen": {"base_url": "https://openrouter.ai/api/v1", "model": "qwen/qwen3-vl-235b-a22b-instruct",
                        "key_env": "OPENROUTER_API_KEY", "price_in": 0.21, "price_out": 1.90, "currency": "USD"},
    # NVIDIA API Catalog (build.nvidia.com): бесплатные кредиты, цена 0 условно
    "nvidia-nemotron": {"base_url": "https://integrate.api.nvidia.com/v1", "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                        "key_env": "NVIDIA_KEY", "extra": {"chat_template_kwargs": {"enable_thinking": False}},
                        "price_in": 0, "price_out": 0, "currency": "USD"},
    "nvidia-llama90": {"base_url": "https://integrate.api.nvidia.com/v1", "model": "meta/llama-3.2-90b-vision-instruct",
                       "key_env": "NVIDIA_KEY", "price_in": 0, "price_out": 0, "currency": "USD"},
    "ollama-gemma": {"base_url": "http://localhost:11434/v1", "model": "gemma3:4b", "key_env": None,  # локальный судья
                     "price_in": 0, "price_out": 0, "currency": "USD"},
    "ollama-qwen": {"base_url": "http://localhost:11434/v1", "model": "qwen2.5vl:3b", "key_env": None,
                    "price_in": 0, "price_out": 0, "currency": "USD"},
    "ollama-qwen7": {"base_url": "http://localhost:11434/v1", "model": "qwen2.5vl:7b", "key_env": None,
                     "price_in": 0, "price_out": 0, "currency": "USD"},
}


def _env(name, env_file=None):
    """os.environ → prototype/.env → .env пресета → переменные пользователя Windows (setx виден только новым процессам)."""
    if v := os.environ.get(name):
        return v
    for f in (LOCAL_ENV, env_file):
        if f and Path(f).exists():
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                k, _, v = line.partition("=")
                if k.strip() == name and (v := v.strip().strip('"\'')):
                    return v
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                return winreg.QueryValueEx(key, name)[0]
        except OSError:
            pass
    return None


def image_url(path, max_side=768, crop=None):
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(crop)
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class LLM:
    def __init__(self, name, **over):
        cfg = {**BACKENDS[name], **over}
        f = cfg.get("env_file")
        for k in ("base_url", "model"):
            if cfg.get(k + "_env") and (v := _env(cfg[k + "_env"], f)):
                cfg[k] = v
        self.name, self.cfg = name, cfg
        self.model = cfg["model"].format(**{k: _env(k, f) or "" for k in re.findall(r"{(\w+)}", cfg["model"])})
        self.headers = {"Content-Type": "application/json"}
        if cfg.get("key_env"):
            key = _env(cfg["key_env"], f)
            if not key:
                raise SystemExit(f"{name}: нет ключа в переменной {cfg['key_env']}")
            self.headers["Authorization"] = f"Bearer {key}"
        if cfg.get("project_env") and (v := _env(cfg["project_env"], f)):  # Yandex: каталог (необязателен, он есть в gpt://)
            self.headers["OpenAI-Project"] = v
        self.tokens_in = self.tokens_out = 0

    def cost(self, tin=None, tout=None):
        tin, tout = (self.tokens_in, self.tokens_out) if tin is None else (tin, tout)
        return (tin * self.cfg["price_in"] + tout * self.cfg["price_out"]) / 1e6

    def chat(self, prompt, image=None, system=None, max_side=768, crop=None, json_mode=False,
             max_tokens=1200, temperature=0.3, retries=6):
        """→ (text, info{model, s, tokens_in, tokens_out, cost}). Повтор на 429/5xx/таймаут с экспоненциальной паузой."""
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image_url", "image_url": {"url": image_url(image, max_side, crop)}})
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body = {"model": self.model, "messages": msgs, "max_tokens": max_tokens, "temperature": temperature,
                **self.cfg.get("extra", {})}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.cfg["base_url"].rstrip("/") + "/chat/completions",
                                     json.dumps(body).encode(), self.headers)
        t0 = time.time()
        for k in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                err = e.read().decode(errors="replace")[:500]
                if e.code == 402:  # кончился баланс — дальше все вызовы упадут, останавливаем прогон
                    raise SystemExit(f"{self.name} HTTP 402: нет средств на балансе — пополнить и перезапустить")
                if e.code not in (408, 409, 429, 500, 502, 503, 504) or k == retries - 1:
                    raise RuntimeError(f"{self.name} HTTP {e.code}: {err}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if k == retries - 1:
                    raise RuntimeError(f"{self.name}: {e}") from None
            time.sleep(2 ** k)
        u = resp.get("usage") or {}
        tin, tout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        self.tokens_in += tin
        self.tokens_out += tout
        text = resp["choices"][0]["message"].get("content") or ""
        text = re.sub(r"(?s)<think>.*?</think>", "", text).strip()
        return text, {"backend": self.name, "model": self.model.split("/")[-1], "s": round(time.time() - t0, 2),
                      "tokens_in": tin, "tokens_out": tout, "cost": round(self.cost(tin, tout), 6),
                      "currency": self.cfg["currency"]}


def parse_json(text):
    """JSON из ответа модели: снимает ```json-обёртку, берёт первый {...}."""
    m = re.search(r"(?s)\{.*\}", text)
    return json.loads(m.group(0)) if m else None


if __name__ == "__main__":
    llm = LLM(sys.argv[1])
    text, info = llm.chat(sys.argv[3] if len(sys.argv) > 3 else "Опиши изображение одним предложением.",
                          image=sys.argv[2] if len(sys.argv) > 2 else None)
    print(text, "\n", info)
