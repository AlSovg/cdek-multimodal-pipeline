# Мультимодальный пайплайн для логистики

Прототип для подготовки русскоязычных наборов «изображение + инструкция + ответ» на примере кейса СДЭК. Пайплайн формирует примеры для извлечения полей накладных, определения повреждений упаковки и описания посылок. Источники — синтетические накладные и сцены с коробками, а также фотографии из отдельно подключаемых наборов.

## Быстрый запуск

Для генерации накладных использовались Python 3.12 и штатные шрифты Windows.

```bash
python -m pip install -r requirements.txt
python gen_labels.py --n 8 --out data/labels --seed 0
python check.py --labels data/labels
```

На выходе — PNG и JSON с эталонными полями накладных. Имена, адреса и другие поля в синтетике генерируются Faker.

## Этапы пайплайна

| Этап | Скрипты | Результат |
|---|---|---|
| Синтетика | `gen_labels.py`, `fetch_assets.py`, `render_boxes.py`, `check.py` | Накладные, сцены с коробками, эталонная разметка и самопроверка |
| Реальные фото | `fetch_real.py`, `own_kit.py`, `filter.py` | Список источников, дедупликация, маскирование полей и манифест |
| Инструкции и экспорт | `instruct.py`, `llm.py`, `export_llava.py` | Генерация и оценка инструкций, экспорт LLaVA |
| Апробация | `train.py`, `eval.py` | Дообучение Qwen2-VL с QLoRA и замер на отложенной выборке |

Для 3D установите BlenderProc, затем скачайте [ассеты CC0](assets/ASSETS.md) и запустите рендер.

```bash
python -m pip install blenderproc
python fetch_assets.py
blenderproc run render_boxes.py --labels data/labels --out data/render --n 8
python check.py --labels data/labels --render data/render
```

Для загрузки и фильтрации фото нужны `remotezip`, `pyarrow`, `ImageHash`, `Natasha`, `EasyOCR` и `sentence-transformers`. Для проверки согласия разметчиков нужны `scipy` и `scikit-learn`. Источники фото и их лицензии указаны в `fetch_real.py`. Маскирование автоматизировано, поэтому перед распространением реальных примеров проверьте результат вручную.

Облачные этапы читают параметры из окружения или локального файла `.env` рядом с `llm.py`. Для настроек по умолчанию генератору нужны `LLM_API_KEY` и `YANDEX_CLOUD_FOLDER`, судье — `NVIDIA_KEY`. Доступные пресеты и переменные перечислены в `llm.py`.

```bash
python instruct.py synth
python instruct.py real --pilot
python instruct.py judge
python export_llava.py
```

Для дообучения установите PyTorch с поддержкой CUDA, `transformers`, `peft`, `bitsandbytes` и `matplotlib`. Подготовьте экспортированные данные и отдельную тестовую выборку перед запуском `train.py` и `eval.py`. Полный эксперимент включает загрузку моделей и использует GPU.

В репозитории опубликованы исходный код и инструкции. Входные наборы, ключи доступа, логи прогонов и веса моделей хранятся отдельно.
