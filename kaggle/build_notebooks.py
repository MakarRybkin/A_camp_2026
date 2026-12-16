"""Собирает два ноутбука для обучения на Kaggle.

- kaggle/bio_mmbert/bio_mmbert.ipynb — BIO-разметка токенов, jhu-clsp/mmBERT-base;
- kaggle/qa_xlmr/qa_xlmr.ipynb — извлекающий QA (как SQuAD 2.0), FacebookAI/xlm-roberta-large.

Общий код (данные, метрика, батчи, цикл обучения, отчёт) одинаковый в обоих ноутбуках.
Запуск из корня проекта:  python kaggle/build_notebooks.py
"""
from pathlib import Path

import nbformat

ROOT = Path("kaggle")


def md(text):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text):
    return nbformat.v4.new_code_cell(text.strip())


# ============================================================ общие ячейки

SETUP = r'''
import importlib.metadata
import subprocess
import sys

# mmBERT (архитектура ModernBERT) требует transformers >= 4.48
transformers_version = importlib.metadata.version("transformers")
major, minor = transformers_version.split(".")[:2]
if (int(major), int(minor)) < (4, 48):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.48"], check=True)

import copy
import glob
import json
import math
import os
import random
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup

ON_KAGGLE = os.path.exists("/kaggle/input")
if ON_KAGGLE:
    OUT_DIR = "/kaggle/working"
else:
    OUT_DIR = "local_out"
os.makedirs(OUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(OUT_DIR, "train_log.txt")
log_file = open(LOG_PATH, "w", encoding="utf-8")
START_TIME = time.time()


def log(*parts):
    # Печатает строку с временем от старта и дублирует её в train_log.txt
    minutes = (time.time() - START_TIME) / 60
    line = f"[{minutes:7.2f} мин] " + " ".join(str(part) for part in parts)
    print(line, flush=True)
    log_file.write(line + "\n")
    log_file.flush()


transformers.logging.set_verbosity_info()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_GPU = torch.cuda.device_count()

log("ON_KAGGLE:", ON_KAGGLE, "| python", sys.version.split()[0], "| torch", torch.__version__,
    "| transformers", transformers.__version__)
for i in range(N_GPU):
    props = torch.cuda.get_device_properties(i)
    log(f"GPU {i}: {props.name}, {props.total_memory / 1024**3:.1f} GB")
'''

DATA = r'''
def find_data_dir():
    if ON_KAGGLE:
        found = glob.glob("/kaggle/input/**/train_clean.csv", recursive=True)
        return os.path.dirname(found[0])
    for candidate in ["../data", "kaggle/data"]:
        if os.path.exists(os.path.join(candidate, "train_clean.csv")):
            return candidate
    raise FileNotFoundError("train_clean.csv не найден")


DATA_DIR = find_data_dir()
train_full = pd.read_csv(os.path.join(DATA_DIR, "train_clean.csv"), dtype=str, keep_default_na=False)
val = pd.read_csv(os.path.join(DATA_DIR, "val_clean.csv"), dtype=str, keep_default_na=False)
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), dtype=str, keep_default_na=False)
test["target"] = "NONE"  # в test разметки нет, колонка нужна только для общего кода

VERTICALS = ["Goods", "Realty", "Services", "Transport"]
BUYER_PREFIX = "Покупатель: "
SELLER_PREFIX = "Продавец: "


def build_dialog(msgs):
    # Склеивает реплики в один текст. Возвращает текст и границы реплик покупателя в символах.
    parts = []
    buyer_ranges = []
    position = 0
    for i, msg in enumerate(msgs):
        if i > 0:
            parts.append("\n")
            position += 1
        if msg["side"]:
            prefix = SELLER_PREFIX
        else:
            prefix = BUYER_PREFIX
        parts.append(prefix)
        position += len(prefix)
        text = msg["text"]
        if not msg["side"]:
            buyer_ranges.append((position, position + len(text)))
        parts.append(text)
        position += len(text)
    return "".join(parts), buyer_ranges


def find_target_spans(text, buyer_ranges, target):
    # Все вхождения target в репликах покупателя, где target стоит отдельным числом
    spans = []
    if target == "NONE":
        return spans
    for range_start, range_end in buyer_ranges:
        message = text[range_start:range_end]
        for match in re.finditer(re.escape(target), message):
            start = match.start()
            end = match.end()
            digit_before = start > 0 and message[start - 1].isdigit()
            digit_after = end < len(message) and message[end].isdigit()
            if not digit_before and not digit_after:
                spans.append((range_start + start, range_start + end))
    return spans


def prepare(df):
    texts = []
    buyer_ranges_list = []
    spans_list = []
    for payload, target in zip(df["payload"], df["target"]):
        text, buyer_ranges = build_dialog(json.loads(payload))
        texts.append(text)
        buyer_ranges_list.append(buyer_ranges)
        spans_list.append(find_target_spans(text, buyer_ranges, target))
    df = df.copy()
    df["text"] = texts
    df["buyer_ranges"] = buyer_ranges_list
    df["spans"] = spans_list
    df["has_price"] = df["target"] != "NONE"
    return df.reset_index(drop=True)


def split_dev(df, share, seed):
    # Отделяем dev со стратификацией по вертикали и наличию цены
    rng = np.random.default_rng(seed)
    dev_index = []
    for _, group in df.groupby(["vertical", "has_price"]):
        n_dev = int(round(len(group) * share))
        chosen = rng.choice(group.index.to_numpy(), size=n_dev, replace=False)
        dev_index.extend(chosen.tolist())
    is_dev = df.index.isin(dev_index)
    return df.loc[~is_dev].reset_index(drop=True), df.loc[is_dev].reset_index(drop=True)


train_full = prepare(train_full)
val = prepare(val)
test = prepare(test)
train, dev = split_dev(train_full, CFG["dev_share"], CFG["seed"])

if CFG["smoke"]:
    train = train.sample(CFG["smoke_rows"], random_state=0).reset_index(drop=True)
    dev = dev.sample(CFG["smoke_rows"] // 2, random_state=0).reset_index(drop=True)
    val = val.sample(CFG["smoke_rows"] // 2, random_state=0).reset_index(drop=True)
    test = test.sample(CFG["smoke_rows"] // 2, random_state=0).reset_index(drop=True)

for name, df in [("train", train), ("dev", dev), ("val", val), ("test", test)]:
    log(f"{name}: {len(df)} диалогов, с ценой {int(df['has_price'].sum())}")

no_span = train.loc[train["has_price"] & (train["spans"].map(len) == 0)]
log("диалогов с ценой, где target не нашёлся у покупателя (должно быть 0):", len(no_span))
log("пример текста диалога:\n" + train["text"].iloc[0][:500])
'''

METRIC = r'''
def f1_by_vertical(df, predictions):
    # F1 = 2C / (P + T) по каждой вертикали и макро-F1 по вертикалям
    rows = []
    for vertical in VERTICALS:
        part = df.loc[df["vertical"] == vertical]
        p = 0
        t = 0
        c = 0
        for chat_id, target in zip(part["chat_id"], part["target"]):
            prediction = predictions[chat_id]
            if prediction != "NONE":
                p += 1
            if target != "NONE":
                t += 1
            if prediction != "NONE" and prediction == target:
                c += 1
        if p + t > 0:
            f1 = 2 * c / (p + t)
        else:
            f1 = 1.0
        rows.append({"vertical": vertical, "P": p, "T": t, "C": c, "F1": round(f1, 4)})
    table = pd.DataFrame(rows)
    return table, float(table["F1"].mean())


ANSWER_STRIP = " \t\n?!,;:"
RANGE_RE = re.compile(r"^\d[\d\s.,]*\s*[-–—]\s*(\d.*)$")


def clean_answer(answer):
    # Пробелы по краям и завершающие знаки препинания в ответ не входят
    answer = answer.strip(ANSWER_STRIP)
    if not CFG["strict_cleanup"]:
        return answer
    # Токенизатор XLM-R склеивает дефис, точку и скобку с числом («-30000₽», «5-6», «25.», «20)»).
    # Дефис в начале убираем, у диапазона «A-B» берём верхнюю границу, как требует условие.
    answer = answer.lstrip("-–—").strip()
    match = RANGE_RE.match(answer)
    if match:
        answer = match.group(1)
    answer = answer.rstrip(")").strip(ANSWER_STRIP)
    if re.search(r"\d\.$", answer):
        answer = answer[:-1]
    return answer


def char_in_buyer(start, end, buyer_ranges):
    for range_start, range_end in buyer_ranges:
        if start < range_end and end > range_start:
            return True
    return False


def choose_threshold(df, results):
    # results: chat_id -> (score, answer). Перебираем порог и берём лучший по макро-F1 на этом df.
    scores = np.array([results[chat_id][0] for chat_id in df["chat_id"]])
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 201)))
    best_threshold = None
    best_f1 = -1.0
    for threshold in candidates:
        predictions = apply_threshold(results, threshold)
        _, f1 = f1_by_vertical(df, predictions)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold, best_f1


def apply_threshold(results, threshold):
    predictions = {}
    for chat_id, (score, answer) in results.items():
        if score >= threshold and answer != "":
            predictions[chat_id] = answer
        else:
            predictions[chat_id] = "NONE"
    return predictions
'''

BATCHING = r'''
def make_batches(lengths, max_tokens, max_batch, shuffle, seed):
    # Группируем примеры похожей длины, чтобы меньше тратить на паддинг.
    # Размер батча ограничен числом токенов (длина самого длинного * число примеров).
    rng = np.random.default_rng(seed)
    lengths = np.asarray(lengths)
    if shuffle:
        sort_key = lengths + rng.uniform(0, 8, size=len(lengths))
    else:
        sort_key = lengths
    order = np.argsort(sort_key, kind="stable")

    batches = []
    current = []
    current_max = 0
    for index in order:
        new_max = max(current_max, int(lengths[index]))
        too_many_tokens = new_max * (len(current) + 1) > max_tokens
        if current and (too_many_tokens or len(current) >= max_batch):
            batches.append(current)
            current = []
            new_max = int(lengths[index])
        current.append(int(index))
        current_max = new_max
    if current:
        batches.append(current)
    if shuffle:
        rng.shuffle(batches)
    return batches


def unwrap(model):
    if isinstance(model, torch.nn.DataParallel):
        return model.module
    return model


def gpu_memory():
    if N_GPU == 0:
        return "cpu"
    parts = []
    for i in range(N_GPU):
        parts.append(f"{torch.cuda.max_memory_allocated(i) / 1024**3:.1f}G")
    return "/".join(parts)
'''

TRAIN_LOOP = r'''
def train_model(model, features, collate, evaluate, cfg):
    # Цикл обучения с подробным логом: каждый шаг пишем loss, lr, норму градиента, размер батча.
    # evaluate() считает loss и макро-F1 на dev; лучшие веса держим в памяти.
    no_decay = ["bias", "LayerNorm.weight", "norm.weight"]
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if any(word in name for word in no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": cfg["weight_decay"]},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.98), eps=1e-6,
    )

    lengths = [len(f["input_ids"]) for f in features]
    batches_per_epoch = len(make_batches(lengths, cfg["max_tokens"], cfg["max_batch"], True, cfg["seed"]))
    total_steps = batches_per_epoch * cfg["epochs"]
    warmup_steps = int(total_steps * cfg["warmup"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log(f"обучение: {len(features)} примеров, {batches_per_epoch} батчей на эпоху, "
        f"{cfg['epochs']} эпох, всего {total_steps} шагов, warmup {warmup_steps}")

    history = []        # каждый шаг обучения
    eval_history = []   # каждая оценка на dev
    best_f1 = -1.0
    best_state = None
    evals_without_improvement = 0
    step = 0
    stop = False
    train_start = time.time()

    for epoch in range(cfg["epochs"]):
        model.train()
        batches = make_batches(lengths, cfg["max_tokens"], cfg["max_batch"], True, cfg["seed"] + epoch)
        # оценка на dev равномерно evals_per_epoch раз за эпоху, последняя — в конце эпохи
        eval_points = set()
        for k in range(1, cfg["evals_per_epoch"] + 1):
            eval_points.add(int(round(len(batches) * k / cfg["evals_per_epoch"])))
        running_loss = 0.0
        for batch_number, batch_indices in enumerate(batches, start=1):
            batch = collate([features[i] for i in batch_indices])
            for key in batch:
                batch[key] = batch[key].to(DEVICE)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss.mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1

            loss_value = float(loss.item())
            running_loss += loss_value
            lr_value = scheduler.get_last_lr()[0]
            history.append({"step": step, "epoch": epoch + 1, "loss": loss_value, "lr": lr_value,
                            "grad_norm": float(grad_norm), "batch_size": len(batch_indices),
                            "seq_len": int(batch["input_ids"].shape[1])})
            log(f"эпоха {epoch + 1} шаг {step}/{total_steps} loss {loss_value:.5f} "
                f"(среднее за эпоху {running_loss / batch_number:.5f}) lr {lr_value:.2e} "
                f"grad_norm {float(grad_norm):.3f} батч {len(batch_indices)}x{batch['input_ids'].shape[1]} "
                f"память {gpu_memory()}")

            if batch_number in eval_points:
                dev_loss, dev_f1, dev_table = evaluate(model)
                eval_history.append({"step": step, "epoch": epoch + 1, "dev_loss": dev_loss, "dev_f1": dev_f1})
                log(f"--- оценка на dev, шаг {step}: loss {dev_loss:.5f}, макро-F1 {dev_f1:.4f}\n"
                    + dev_table.to_string(index=False))
                if dev_f1 > best_f1:
                    best_f1 = dev_f1
                    best_state = {k: v.detach().to("cpu").clone() for k, v in unwrap(model).state_dict().items()}
                    evals_without_improvement = 0
                    log(f"--- новый лучший dev F1 {best_f1:.4f}, веса сохранены")
                else:
                    evals_without_improvement += 1
                    log(f"--- без улучшения {evals_without_improvement} оценок подряд (лучший {best_f1:.4f})")
                model.train()
                if evals_without_improvement >= cfg["patience"]:
                    log("ранняя остановка: dev F1 не растёт")
                    stop = True

            minutes = (time.time() - train_start) / 60
            if minutes > cfg["train_time_limit_min"]:
                log(f"остановка по времени: {minutes:.1f} мин")
                stop = True
            if stop:
                break
        log(f"эпоха {epoch + 1} закончена, средний loss {running_loss / max(1, batch_number):.5f}")
        if stop:
            break

    if best_state is not None:
        unwrap(model).load_state_dict(best_state)
        log(f"загружены лучшие веса, dev F1 {best_f1:.4f}")
    return history, eval_history
'''

REPORT = r'''
def plot_curves(history, eval_history, path):
    steps = [h["step"] for h in history]
    losses = np.array([h["loss"] for h in history])
    window = max(1, len(losses) // 50)
    smooth = np.convolve(losses, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(steps, losses, color="#257de0", alpha=0.25, linewidth=1, label="train loss (шаг)")
    axes[0].plot(steps[window - 1:], smooth, color="#257de0", linewidth=2, label=f"train loss (среднее за {window})")
    if eval_history:
        axes[0].plot([e["step"] for e in eval_history], [e["dev_loss"] for e in eval_history],
                     "o-", color="#191919", linewidth=2, markersize=6, label="dev loss")
    axes[0].set_xlabel("шаг")
    axes[0].set_ylabel("loss")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(color="#e5e5e5")
    if eval_history:
        axes[1].plot([e["step"] for e in eval_history], [e["dev_f1"] for e in eval_history],
                     "o-", color="#257de0", linewidth=2, markersize=6)
    axes[1].set_xlabel("шаг")
    axes[1].set_ylabel("макро-F1 на dev")
    axes[1].grid(color="#e5e5e5")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


def final_report(model, tokenizer, history, eval_history, predict_results):
    # 1. порог на dev; 2. итоговая F1 на val; 3. ответы на test; 4. сохранение всего
    dev_results = predict_results(model, dev, "dev")
    threshold, dev_f1 = choose_threshold(dev, dev_results)
    dev_table, _ = f1_by_vertical(dev, apply_threshold(dev_results, threshold))
    log(f"порог по dev: {threshold:.4f}, макро-F1 на dev {dev_f1:.4f}\n" + dev_table.to_string(index=False))

    val_results = predict_results(model, val, "val")
    val_predictions = apply_threshold(val_results, threshold)
    val_table, val_f1 = f1_by_vertical(val, val_predictions)
    log("=" * 70)
    log(f"ИТОГ: макро-F1 на VAL = {val_f1:.4f} (порог {threshold:.4f}, выбран на dev)\n"
        + val_table.to_string(index=False))
    log("=" * 70)

    test_results = predict_results(model, test, "test")
    test_predictions = apply_threshold(test_results, threshold)
    answer = pd.DataFrame({"chat_id": test["chat_id"], "target_price": [test_predictions[c] for c in test["chat_id"]]})
    answer.to_csv(os.path.join(OUT_DIR, "answer.csv"), index=False)
    log(f"answer.csv: {len(answer)} строк, из них с ценой {(answer['target_price'] != 'NONE').sum()}")

    val_out = val[["chat_id", "vertical", "target"]].copy()
    val_out["prediction"] = [val_predictions[c] for c in val_out["chat_id"]]
    val_out["score"] = [val_results[c][0] for c in val_out["chat_id"]]
    val_out["best_span"] = [val_results[c][1] for c in val_out["chat_id"]]
    val_out.to_csv(os.path.join(OUT_DIR, "val_predictions.csv"), index=False)

    metrics = {
        "model": CFG["model_name"], "threshold": threshold, "dev_macro_f1": dev_f1, "val_macro_f1": val_f1,
        "val_by_vertical": val_table.to_dict(orient="records"), "dev_by_vertical": dev_table.to_dict(orient="records"),
        "config": CFG,
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "log_history.json"), "w", encoding="utf-8") as f:
        json.dump({"train": history, "eval": eval_history}, f, ensure_ascii=False)
    plot_curves(history, eval_history, os.path.join(OUT_DIR, "loss_curve.png"))

    model_dir = os.path.join(OUT_DIR, "model")
    to_save = unwrap(model).half()
    to_save.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    with open(os.path.join(model_dir, "inference_config.json"), "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "config": CFG,
                   "buyer_prefix": BUYER_PREFIX, "seller_prefix": SELLER_PREFIX}, f, ensure_ascii=False, indent=2)
    log("сохранено в", OUT_DIR, ":", sorted(os.listdir(OUT_DIR)))
    return val_f1
'''


# ============================================================ BIO / mmBERT

BIO_CONFIG = r'''
CFG = {
    "model_name": "jhu-clsp/mmBERT-base",
    "max_len": 2048,              # mmBERT держит до 8192, 2048 хватает почти всем диалогам
    "strict_cleanup": False,      # токенизатор mmBERT режет цены правильно, доп. очистка ответа только вредит
    "stride": 256,                # перекрытие окон для редких длинных диалогов
    "lr": 4e-5,
    "weight_decay": 0.01,
    "warmup": 0.1,
    "epochs": 4,
    "max_tokens": 16384,          # токенов в батче на обе GPU (по 8192 на каждую)
    "max_batch": 32,
    "max_grad_norm": 1.0,
    "evals_per_epoch": 2,
    "patience": 3,
    "train_time_limit_min": 150,  # обучение не дольше 2,5 часа
    "dev_share": 0.1,
    "seed": 42,
    "smoke": False,
    "smoke_rows": 120,
}
if not ON_KAGGLE:
    # локальная проверка кода: маленькая случайная модель с настоящим токенизатором
    CFG.update({"smoke": True, "max_len": 256, "stride": 64, "epochs": 1, "max_tokens": 2048, "lr": 1e-3})

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
log("CFG:", json.dumps(CFG, ensure_ascii=False))
'''

BIO_FEATURES = r'''
LABEL_O = 0
LABEL_B = 1
LABEL_I = 2
tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
log("токенизатор:", type(tokenizer).__name__, "| словарь", len(tokenizer), "| pad", tokenizer.pad_token_id)


def make_bio_features(df):
    # Режем диалог на окна до max_len токенов; токены внутри target у покупателя получают B/I, остальные O
    features = []
    for row_index in range(len(df)):
        text = df.at[row_index, "text"]
        buyer_ranges = df.at[row_index, "buyer_ranges"]
        spans = df.at[row_index, "spans"]
        encoding = tokenizer(text, truncation=True, max_length=CFG["max_len"], stride=CFG["stride"],
                             return_overflowing_tokens=True, return_offsets_mapping=True,
                             return_special_tokens_mask=True)
        for window in range(len(encoding["input_ids"])):
            input_ids = encoding["input_ids"][window]
            offsets = encoding["offset_mapping"][window]
            special = encoding["special_tokens_mask"][window]
            labels = []
            is_buyer = []
            for t, (start, end) in enumerate(offsets):
                if special[t] == 1 or start == end:
                    labels.append(-100)
                    is_buyer.append(False)
                else:
                    labels.append(LABEL_O)
                    is_buyer.append(char_in_buyer(start, end, buyer_ranges))
            for span_start, span_end in spans:
                first = True
                for t, (start, end) in enumerate(offsets):
                    if labels[t] == -100 or end <= span_start or start >= span_end:
                        continue
                    if first:
                        labels[t] = LABEL_B
                        first = False
                    else:
                        labels[t] = LABEL_I
            features.append({"row_index": row_index, "input_ids": input_ids, "offsets": offsets,
                             "labels": labels, "is_buyer": is_buyer})
    return features


def collate_bio(batch_features):
    max_len = max(len(f["input_ids"]) for f in batch_features)
    input_ids = []
    attention_mask = []
    labels = []
    for f in batch_features:
        pad = max_len - len(f["input_ids"])
        input_ids.append(f["input_ids"] + [tokenizer.pad_token_id] * pad)
        attention_mask.append([1] * len(f["input_ids"]) + [0] * pad)
        labels.append(f["labels"] + [-100] * pad)
    return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels)}


train_features = make_bio_features(train)
dev_features = make_bio_features(dev)
log("окон: train", len(train_features), "dev", len(dev_features))
lengths = np.array([len(f["input_ids"]) for f in train_features])
windows_per_dialog = pd.Series([f["row_index"] for f in train_features]).value_counts()
log("длина окна в токенах: медиана", int(np.median(lengths)), "| 99%", int(np.percentile(lengths, 99)),
    "| макс", int(lengths.max()), "| диалогов, разрезанных на несколько окон:", int((windows_per_dialog > 1).sum()))
'''

BIO_CHECK = r'''
# Проверка разметки: собираем ответ из токенов с метками B/I и сравниваем с target.
# Это верхняя граница точности из-за того, как токенизатор режет текст (например «2000заберу»).
def answer_from_labels(feature, text):
    tokens = [t for t, label in enumerate(feature["labels"]) if label in (LABEL_B, LABEL_I)]
    if not tokens:
        return ""
    first_b = None
    for t in tokens:
        if feature["labels"][t] == LABEL_B:
            first_b = t
            break
    end_t = first_b
    while end_t + 1 < len(feature["labels"]) and feature["labels"][end_t + 1] == LABEL_I:
        end_t += 1
    return clean_answer(text[feature["offsets"][first_b][0]:feature["offsets"][end_t][1]])


exact = 0
total = 0
mismatches = []
for f in train_features:
    target = train.at[f["row_index"], "target"]
    if target == "NONE":
        continue
    recovered = answer_from_labels(f, train.at[f["row_index"], "text"])
    if recovered == "":
        continue
    total += 1
    if recovered == target:
        exact += 1
    elif len(mismatches) < 15:
        mismatches.append((target, recovered))
log(f"ответ из меток токенов совпадает с target: {exact}/{total} = {exact / max(1, total):.4f}")
log("примеры несовпадений (target -> из токенов):", mismatches)
'''

BIO_MODEL = r'''
from transformers import AutoModelForTokenClassification

if CFG["smoke"]:
    config = AutoConfig.from_pretrained(CFG["model_name"], num_labels=3)
    config.hidden_size = 64
    config.intermediate_size = 128
    config.num_hidden_layers = 2
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:2]
    config.num_attention_heads = 2
    config.reference_compile = False
    model = AutoModelForTokenClassification.from_config(config)
else:
    model = AutoModelForTokenClassification.from_pretrained(
        CFG["model_name"], num_labels=3, attn_implementation="sdpa",
        id2label={0: "O", 1: "B", 2: "I"}, label2id={"O": 0, "B": 1, "I": 2},
    )
    # в transformers 4.x ModernBERT может включить torch.compile; отключаем (в 5.x флага нет и он ни на что не влияет)
    model.config.reference_compile = False
model.to(DEVICE)
if N_GPU > 1:
    model = torch.nn.DataParallel(model)
n_params = sum(p.numel() for p in model.parameters())
log(f"модель {CFG['model_name']}: {n_params / 1e6:.1f}M параметров, GPU: {N_GPU}")
'''

BIO_PREDICT = r'''
@torch.no_grad()
def predict_bio(model, features):
    # Вероятности O/B/I для каждого токена каждого окна и средний loss
    model.eval()
    lengths = [len(f["input_ids"]) for f in features]
    batches = make_batches(lengths, CFG["max_tokens"], CFG["max_batch"], False, 0)
    probs = [None] * len(features)
    total_loss = 0.0
    for batch_indices in batches:
        batch = collate_bio([features[i] for i in batch_indices])
        for key in batch:
            batch[key] = batch[key].to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            outputs = model(**batch)
        total_loss += float(outputs.loss.mean().item()) * len(batch_indices)
        batch_probs = torch.softmax(outputs.logits.float(), dim=-1).cpu().numpy()
        for row, i in enumerate(batch_indices):
            probs[i] = batch_probs[row, :len(features[i]["input_ids"])]
    return probs, total_loss / max(1, len(features))


def decode_bio(df, features, probs):
    # Для каждого диалога лучший спан: начинается с токена покупателя с высокой p(B),
    # продолжается токенами покупателя, где I вероятнее O и B. Оценка спана = p(B) первого токена.
    best = {}
    for f, p in zip(features, probs):
        text = df.at[f["row_index"], "text"]
        chat_id = df.at[f["row_index"], "chat_id"]
        n = len(f["input_ids"])
        for i in range(n):
            if not f["is_buyer"][i]:
                continue
            score = float(p[i][LABEL_B])
            if score < 0.001:
                continue
            j = i
            while (j + 1 < n and f["is_buyer"][j + 1]
                   and p[j + 1][LABEL_I] > p[j + 1][LABEL_O] and p[j + 1][LABEL_I] > p[j + 1][LABEL_B]):
                j += 1
            start = f["offsets"][i][0]
            end = f["offsets"][j][1]
            answer = clean_answer(text[start:end])
            if "\n" in answer or answer == "":
                continue
            if chat_id not in best or score > best[chat_id][0]:
                best[chat_id] = (score, answer)
    results = {}
    for chat_id in df["chat_id"]:
        if chat_id in best:
            results[chat_id] = best[chat_id]
        else:
            results[chat_id] = (0.0, "")
    return results


def evaluate_bio(model):
    probs, loss = predict_bio(model, dev_features)
    results = decode_bio(dev, dev_features, probs)
    threshold, f1 = choose_threshold(dev, results)
    table, _ = f1_by_vertical(dev, apply_threshold(results, threshold))
    return loss, f1, table


def predict_results_bio(model, df, name):
    features = make_bio_features(df)
    probs, loss = predict_bio(model, features)
    log(f"предсказание на {name}: {len(features)} окон, loss {loss:.5f}")
    return decode_bio(df, features, probs)
'''


# ============================================================ QA / XLM-R

QA_CONFIG = r'''
CFG = {
    "model_name": "FacebookAI/xlm-roberta-large",
    "question": "Какую максимальную цену покупатель готов заплатить?",
    "max_len": 512,               # предел XLM-R
    "stride": 128,                # перекрытие окон диалога
    "max_answer_tokens": 30,
    "strict_cleanup": True,       # убираем дефис/точку/скобку, которые токенизатор XLM-R склеивает с числом
    "top_k": 20,
    "lr": 1.5e-5,
    "weight_decay": 0.01,
    "warmup": 0.1,
    "epochs": 3,
    "max_tokens": 8192,           # токенов в батче на обе GPU (по 4096 на каждую)
    "max_batch": 32,
    "max_grad_norm": 1.0,
    "evals_per_epoch": 2,
    "patience": 3,
    "train_time_limit_min": 150,  # обучение не дольше 2,5 часа
    "dev_share": 0.1,
    "seed": 42,
    "smoke": False,
    "smoke_rows": 120,
}
if not ON_KAGGLE:
    # локальная проверка кода: маленькая случайная модель с настоящим токенизатором
    CFG.update({"smoke": True, "max_len": 256, "stride": 64, "epochs": 1, "max_tokens": 2048, "lr": 1e-3})

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
log("CFG:", json.dumps(CFG, ensure_ascii=False))
'''

QA_FEATURES = r'''
tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
log("токенизатор:", type(tokenizer).__name__, "| словарь", len(tokenizer), "| pad", tokenizer.pad_token_id)


def make_qa_features(df):
    # Вопрос + окно диалога. Ответ в окне — первое вхождение target у покупателя, иначе индекс 0 (<s>, «ответа нет»)
    features = []
    for row_index in range(len(df)):
        text = df.at[row_index, "text"]
        buyer_ranges = df.at[row_index, "buyer_ranges"]
        spans = df.at[row_index, "spans"]
        encoding = tokenizer(CFG["question"], text, truncation="only_second", max_length=CFG["max_len"],
                             stride=CFG["stride"], return_overflowing_tokens=True, return_offsets_mapping=True)
        for window in range(len(encoding["input_ids"])):
            input_ids = encoding["input_ids"][window]
            offsets = encoding["offset_mapping"][window]
            sequence_ids = encoding.sequence_ids(window)
            is_buyer = []
            context_tokens = []
            for t, (start, end) in enumerate(offsets):
                in_context = sequence_ids[t] == 1 and start < end
                if in_context:
                    context_tokens.append(t)
                is_buyer.append(in_context and char_in_buyer(start, end, buyer_ranges))

            start_position = 0
            end_position = 0
            if spans and context_tokens:
                context_start = offsets[context_tokens[0]][0]
                context_end = offsets[context_tokens[-1]][1]
                for span_start, span_end in spans:
                    if span_start < context_start or span_end > context_end:
                        continue
                    token_start = None
                    token_end = None
                    for t in context_tokens:
                        start, end = offsets[t]
                        if token_start is None and end > span_start:
                            token_start = t
                        if start < span_end:
                            token_end = t
                    if token_start is not None and token_end is not None and token_end >= token_start:
                        start_position = token_start
                        end_position = token_end
                        break
            features.append({"row_index": row_index, "input_ids": input_ids, "offsets": offsets,
                             "is_buyer": is_buyer, "start_position": start_position, "end_position": end_position})
    return features


def collate_qa(batch_features):
    max_len = max(len(f["input_ids"]) for f in batch_features)
    input_ids = []
    attention_mask = []
    for f in batch_features:
        pad = max_len - len(f["input_ids"])
        input_ids.append(f["input_ids"] + [tokenizer.pad_token_id] * pad)
        attention_mask.append([1] * len(f["input_ids"]) + [0] * pad)
    return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attention_mask),
            "start_positions": torch.tensor([f["start_position"] for f in batch_features]),
            "end_positions": torch.tensor([f["end_position"] for f in batch_features])}


train_features = make_qa_features(train)
dev_features = make_qa_features(dev)
n_positive = sum(1 for f in train_features if f["start_position"] > 0)
log("окон: train", len(train_features), f"(с ответом {n_positive})", "dev", len(dev_features))
lengths = np.array([len(f["input_ids"]) for f in train_features])
log("длина окна в токенах: медиана", int(np.median(lengths)), "| 99%", int(np.percentile(lengths, 99)),
    "| макс", int(lengths.max()))
'''

QA_CHECK = r'''
# Проверка разметки: собираем ответ из start/end позиций и сравниваем с target.
# Это верхняя граница точности из-за того, как токенизатор режет текст (например «2000заберу»).
exact = 0
total = 0
mismatches = []
for f in train_features:
    if f["start_position"] == 0:
        continue
    text = train.at[f["row_index"], "text"]
    target = train.at[f["row_index"], "target"]
    recovered = clean_answer(text[f["offsets"][f["start_position"]][0]:f["offsets"][f["end_position"]][1]])
    total += 1
    if recovered == target:
        exact += 1
    elif len(mismatches) < 15:
        mismatches.append((target, recovered))
log(f"ответ из start/end совпадает с target: {exact}/{total} = {exact / max(1, total):.4f}")
log("примеры несовпадений (target -> из токенов):", mismatches)
'''

QA_MODEL = r'''
from transformers import AutoModelForQuestionAnswering

if CFG["smoke"]:
    config = AutoConfig.from_pretrained(CFG["model_name"])
    config.hidden_size = 64
    config.intermediate_size = 128
    config.num_hidden_layers = 2
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:2]
    config.num_attention_heads = 2
    model = AutoModelForQuestionAnswering.from_config(config)
else:
    model = AutoModelForQuestionAnswering.from_pretrained(CFG["model_name"], attn_implementation="sdpa")
model.to(DEVICE)
if N_GPU > 1:
    model = torch.nn.DataParallel(model)
n_params = sum(p.numel() for p in model.parameters())
log(f"модель {CFG['model_name']}: {n_params / 1e6:.1f}M параметров, GPU: {N_GPU}")
'''

QA_PREDICT = r'''
@torch.no_grad()
def predict_qa(model, features):
    # start/end логиты для каждого окна и средний loss
    model.eval()
    lengths = [len(f["input_ids"]) for f in features]
    batches = make_batches(lengths, CFG["max_tokens"], CFG["max_batch"], False, 0)
    start_logits = [None] * len(features)
    end_logits = [None] * len(features)
    total_loss = 0.0
    for batch_indices in batches:
        batch = collate_qa([features[i] for i in batch_indices])
        for key in batch:
            batch[key] = batch[key].to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            outputs = model(**batch)
        total_loss += float(outputs.loss.mean().item()) * len(batch_indices)
        batch_start = outputs.start_logits.float().cpu().numpy()
        batch_end = outputs.end_logits.float().cpu().numpy()
        for row, i in enumerate(batch_indices):
            n = len(features[i]["input_ids"])
            start_logits[i] = batch_start[row, :n]
            end_logits[i] = batch_end[row, :n]
    return start_logits, end_logits, total_loss / max(1, len(features))


def decode_qa(df, features, start_logits, end_logits):
    # Лучший спан среди токенов покупателя по всем окнам; оценка = (start + end) - минимальный «ответа нет»
    best_span = {}
    min_null = {}
    for f, s_logits, e_logits in zip(features, start_logits, end_logits):
        chat_id = df.at[f["row_index"], "chat_id"]
        text = df.at[f["row_index"], "text"]
        null_score = float(s_logits[0] + e_logits[0])
        if chat_id not in min_null or null_score < min_null[chat_id]:
            min_null[chat_id] = null_score
        buyer_tokens = np.where(np.array(f["is_buyer"]))[0]
        if len(buyer_tokens) == 0:
            continue
        top_starts = buyer_tokens[np.argsort(-s_logits[buyer_tokens])[:CFG["top_k"]]]
        top_ends = buyer_tokens[np.argsort(-e_logits[buyer_tokens])[:CFG["top_k"]]]
        for i in top_starts:
            for j in top_ends:
                if j < i or j - i + 1 > CFG["max_answer_tokens"]:
                    continue
                answer = clean_answer(text[f["offsets"][i][0]:f["offsets"][j][1]])
                if "\n" in answer or answer == "":
                    continue
                score = float(s_logits[i] + e_logits[j])
                if chat_id not in best_span or score > best_span[chat_id][0]:
                    best_span[chat_id] = (score, answer)
    results = {}
    for chat_id in df["chat_id"]:
        if chat_id in best_span:
            results[chat_id] = (best_span[chat_id][0] - min_null[chat_id], best_span[chat_id][1])
        else:
            results[chat_id] = (-1e9, "")
    return results


def evaluate_qa(model):
    start_logits, end_logits, loss = predict_qa(model, dev_features)
    results = decode_qa(dev, dev_features, start_logits, end_logits)
    threshold, f1 = choose_threshold(dev, results)
    table, _ = f1_by_vertical(dev, apply_threshold(results, threshold))
    return loss, f1, table


def predict_results_qa(model, df, name):
    features = make_qa_features(df)
    start_logits, end_logits, loss = predict_qa(model, features)
    log(f"предсказание на {name}: {len(features)} окон, loss {loss:.5f}")
    return decode_qa(df, features, start_logits, end_logits)
'''


# ============================================================ requirements

REQUIREMENTS = r'''
# Записываем точные версии пакетов этой среды в requirements.txt,
# чтобы ноутбук можно было повторить: pip install -r requirements.txt
REQUIREMENT_PACKAGES = [
    "torch", "transformers", "tokenizers", "safetensors", "huggingface-hub",
    "numpy", "pandas", "matplotlib", "sentencepiece", "protobuf", "ipykernel",
]

if ON_KAGGLE:
    gpu_names = []
    for i in range(N_GPU):
        gpu_names.append(torch.cuda.get_device_name(i))
    environment = "Kaggle, " + ", ".join(gpu_names)
else:
    environment = "локальная"
lines = [f"# Python {sys.version.split()[0]}; среда, где обучалась модель: {environment}"]
torch_version = importlib.metadata.version("torch")
if "+cu" in torch_version:
    cuda_tag = torch_version.split("+")[1]
    lines.append(f"--extra-index-url https://download.pytorch.org/whl/{cuda_tag}")
for package in REQUIREMENT_PACKAGES:
    try:
        lines.append(f"{package}=={importlib.metadata.version(package)}")
    except importlib.metadata.PackageNotFoundError:
        lines.append(f"# {package}: не установлен")

with open(os.path.join(OUT_DIR, "requirements.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
log("requirements.txt:\n" + "\n".join(lines))
'''



# ============================================================ версия 2: ruRoBERTa-large

# Сохраняем ещё и предсказания на dev: по ним можно честно подобрать ансамбль (веса и порог) без val
REPORT_V2 = REPORT.replace(
    '    dev_table, _ = f1_by_vertical(dev, apply_threshold(dev_results, threshold))\n',
    '    dev_table, _ = f1_by_vertical(dev, apply_threshold(dev_results, threshold))\n'
    '    dev_out = dev[["chat_id", "vertical", "target"]].copy()\n'
    '    dev_predictions = apply_threshold(dev_results, threshold)\n'
    '    dev_out["prediction"] = [dev_predictions[c] for c in dev_out["chat_id"]]\n'
    '    dev_out["score"] = [dev_results[c][0] for c in dev_out["chat_id"]]\n'
    '    dev_out["best_span"] = [dev_results[c][1] for c in dev_out["chat_id"]]\n'
    '    dev_out.to_csv(os.path.join(OUT_DIR, "dev_predictions.csv"), index=False)\n',
)
assert REPORT_V2 != REPORT

# Исправленное декодирование BIO (правило V3, выбрано на dev по скачанной модели mmBERT: dev 0.8656 -> 0.8688).
# Раньше спан обрывался посреди слова («450т» -> «4», «Миллион» -> «Ми»): следующий токен брали,
# только если модель уверенно считала его продолжением цены.
BIO_CONTINUES_SPAN = r"""
def char_class(ch):
    if ch.isdigit():
        return "digit"
    if ch.isalpha():
        return "letter"
    return "other"


def continues_span(text, offsets, p, current, nxt):
    # Продлеваем спан на следующий токен, если:
    # 1) модель считает его продолжением цены: p(I) > p(O);
    # 2) или это кусок того же слова: идёт вплотную и на стыке тот же тип символа (цифра-цифра, буква-буква);
    # 3) или это группа цифр через пробел с заметной p(I) («21 000»).
    if p[nxt][LABEL_I] > p[nxt][LABEL_O]:
        return True
    previous_end = offsets[current][1]
    next_start, next_end = offsets[nxt]
    if next_start == previous_end and next_end > next_start and previous_end > 0:
        left = char_class(text[previous_end - 1])
        right = char_class(text[next_start])
        if left == right and left != "other":
            return True
    piece = text[next_start:next_end].strip()
    gap = text[previous_end:next_start]
    if piece.isdigit() and gap in ("", " ") and p[nxt][LABEL_I] > 0.2:
        return True
    return False


"""
OLD_EXTEND = """            while (j + 1 < n and f["is_buyer"][j + 1]
                   and p[j + 1][LABEL_I] > p[j + 1][LABEL_O] and p[j + 1][LABEL_I] > p[j + 1][LABEL_B]):
                j += 1
"""
NEW_EXTEND = """            while j + 1 < n and f["is_buyer"][j + 1] and continues_span(text, f["offsets"], p, j, j + 1):
                j += 1
"""
assert BIO_PREDICT.count(OLD_EXTEND) == 1
assert BIO_PREDICT.count("def decode_bio(") == 1
BIO_PREDICT_V2 = BIO_PREDICT.replace(OLD_EXTEND, NEW_EXTEND).replace(
    "def decode_bio(", BIO_CONTINUES_SPAN.lstrip("\n") + "def decode_bio(")
BIO_PREDICT_V2 = BIO_PREDICT_V2.replace(
    "    # Для каждого диалога лучший спан: начинается с токена покупателя с высокой p(B),\n"
    "    # продолжается токенами покупателя, где I вероятнее O и B. Оценка спана = p(B) первого токена.\n",
    "    # Для каждого диалога лучший спан: начинается с токена покупателя с высокой p(B),\n"
    "    # продолжается по правилу continues_span. Оценка спана = p(B) первого токена.\n",
)
assert "continues_span(text" in BIO_PREDICT_V2

RUROBERTA_BIO_CONFIG = (
    BIO_CONFIG
    .replace('"model_name": "jhu-clsp/mmBERT-base",', '"model_name": "ai-forever/ruRoberta-large",')
    .replace('"max_len": 2048,              # mmBERT держит до 8192, 2048 хватает почти всем диалогам',
             '"max_len": 512,               # предел RoBERTa')
    .replace('"strict_cleanup": False,      # токенизатор mmBERT режет цены правильно, доп. очистка ответа только вредит',
             '"strict_cleanup": False,      # токенизатор ruRoBERTa режет цены правильно (99,97% target восстанавливаются)')
    .replace('"stride": 256,                # перекрытие окон для редких длинных диалогов',
             '"stride": 128,                # перекрытие окон для длинных диалогов')
    .replace('"lr": 4e-5,', '"lr": 2e-5,')
    .replace('"epochs": 4,', '"epochs": 3,                  # mmBERT переобучался после 2-й эпохи')
    .replace('"max_tokens": 16384,          # токенов в батче на обе GPU (по 8192 на каждую)',
             '"max_tokens": 8192,           # токенов в батче на обе GPU (по 4096 на каждую)')
    .replace('"train_time_limit_min": 150,  # обучение не дольше 2,5 часа',
             '"train_time_limit_min": 90,   # обучение не дольше 1,5 часа')
)
for marker in ["ai-forever/ruRoberta-large", '"max_len": 512,', '"lr": 2e-5,', '"epochs": 3,', '"max_tokens": 8192,',
               '"train_time_limit_min": 90,', '"stride": 128,']:
    assert marker in RUROBERTA_BIO_CONFIG, marker

RUROBERTA_QA_CONFIG = (
    QA_CONFIG
    .replace('"model_name": "FacebookAI/xlm-roberta-large",', '"model_name": "ai-forever/ruRoberta-large",')
    .replace('"max_len": 512,               # предел XLM-R', '"max_len": 512,               # предел RoBERTa')
    .replace('"strict_cleanup": True,       # убираем дефис/точку/скобку, которые токенизатор XLM-R склеивает с числом',
             '"strict_cleanup": False,      # токенизатор ruRoBERTa не склеивает дефис и точку с числом')
    .replace('"epochs": 3,', '"epochs": 4,                  # XLM-R ещё рос на 3-й эпохе')
    .replace('"train_time_limit_min": 150,  # обучение не дольше 2,5 часа',
             '"train_time_limit_min": 90,   # обучение не дольше 1,5 часа')
)
for marker in ["ai-forever/ruRoberta-large", '"strict_cleanup": False,', '"epochs": 4,', '"train_time_limit_min": 90,']:
    assert marker in RUROBERTA_QA_CONFIG, marker



# ============================================================ полное обучение: train + val, без валидации

# Обучаемся на всех размеченных данных. Отложенной выборки нет, поэтому число эпох и порог NONE
# зафиксированы по прогону с dev (bio_rurobert): 3 эпохи, порог 0.6963.
DATA_FULL = DATA + """

if CFG["full_data"]:
    # всё размеченное — в обучение: train (вместе с бывшим dev) + val. Оценки во время обучения нет.
    train = pd.concat([train_full, val], ignore_index=True)
    if CFG["smoke"]:
        train = train.sample(CFG["smoke_rows"], random_state=0).reset_index(drop=True)
    dev = train.head(0).copy()
    log(f"полное обучение: train + val = {len(train)} диалогов, с ценой {int(train['has_price'].sum())}; "
        f"порог NONE зафиксирован: {CFG['fixed_threshold']}")
"""

REPORT_FULL = REPORT + """

def final_report_full(model, tokenizer, history, predict_results):
    # Без валидации: порог фиксированный, считаем только ответы на test и сохраняем всё
    threshold = CFG["fixed_threshold"]
    test_results = predict_results(model, test, "test")
    test_predictions = apply_threshold(test_results, threshold)
    answer = pd.DataFrame({"chat_id": test["chat_id"], "target_price": [test_predictions[c] for c in test["chat_id"]]})
    answer.to_csv(os.path.join(OUT_DIR, "answer.csv"), index=False)
    log(f"answer.csv: {len(answer)} строк, из них с ценой {(answer['target_price'] != 'NONE').sum()} (порог {threshold})")

    test_out = test[["chat_id", "vertical"]].copy()
    test_out["prediction"] = [test_predictions[c] for c in test_out["chat_id"]]
    test_out["score"] = [test_results[c][0] for c in test_out["chat_id"]]
    test_out["best_span"] = [test_results[c][1] for c in test_out["chat_id"]]
    test_out.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"model": CFG["model_name"], "mode": "train + val, без валидации",
                   "threshold": threshold, "train_dialogs": len(train), "config": CFG}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "log_history.json"), "w", encoding="utf-8") as f:
        json.dump({"train": history, "eval": []}, f, ensure_ascii=False)
    plot_curves(history, [], os.path.join(OUT_DIR, "loss_curve.png"))

    model_dir = os.path.join(OUT_DIR, "model")
    to_save = unwrap(model).half()
    to_save.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    with open(os.path.join(model_dir, "inference_config.json"), "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "config": CFG,
                   "buyer_prefix": BUYER_PREFIX, "seller_prefix": SELLER_PREFIX}, f, ensure_ascii=False, indent=2)
    log("сохранено в", OUT_DIR, ":", sorted(os.listdir(OUT_DIR)))
"""

RUROBERTA_BIO_FULL_CONFIG = (
    RUROBERTA_BIO_CONFIG
    .replace('"epochs": 3,                  # mmBERT переобучался после 2-й эпохи',
             '"epochs": 3,                  # как в прогоне с dev: лучший dev F1 в конце 3-й эпохи')
    .replace('"evals_per_epoch": 2,', '"evals_per_epoch": 0,         # валидации нет: обучаем все эпохи до конца')
    .replace('"smoke": False,', '"full_data": True,            # train + val, без валидации\n'
             '    "fixed_threshold": 0.6962955760955809,  # порог NONE из прогона bio_rurobert (выбран на dev)\n'
             '    "smoke": False,')
)
for marker in ['"evals_per_epoch": 0,', '"full_data": True,', '"fixed_threshold": 0.6962955760955809,', '"epochs": 3,']:
    assert marker in RUROBERTA_BIO_FULL_CONFIG, marker


# QA на ruRoBERTa-large на train + val: лучший dev F1 0.8919 был в конце 3-й эпохи (в 4-й dev loss рос),
# поэтому 3 эпохи; порог 8.7197 — из прогона qa_rurobert (выбран на dev).
RUROBERTA_QA_FULL_CONFIG = (
    RUROBERTA_QA_CONFIG
    .replace('"epochs": 4,                  # XLM-R ещё рос на 3-й эпохе',
             '"epochs": 3,                  # в прогоне с dev лучший F1 в конце 3-й эпохи, в 4-й переобучение')
    .replace('"evals_per_epoch": 2,', '"evals_per_epoch": 0,         # валидации нет: обучаем все эпохи до конца')
    .replace('"smoke": False,', '"full_data": True,            # train + val, без валидации\n'
             '    "fixed_threshold": 8.719726562500032,  # порог NONE из прогона qa_rurobert (выбран на dev)\n'
             '    "smoke": False,')
)
for marker in ['"epochs": 3,', '"evals_per_epoch": 0,', '"full_data": True,', '"fixed_threshold": 8.719726562500032,']:
    assert marker in RUROBERTA_QA_FULL_CONFIG, marker


# QA на XLM-R large на train + val: в прогоне с dev лучший F1 0.8993 в середине 3-й эпохи (к концу 0.8953),
# поэтому 3 эпохи; порог 3.9317 — из прогона qa_xlmr (выбран на dev). Очистка ответа для XLM-R остаётся.
XLMR_QA_FULL_CONFIG = (
    QA_CONFIG
    .replace('"evals_per_epoch": 2,', '"evals_per_epoch": 0,         # валидации нет: обучаем все эпохи до конца')
    .replace('"train_time_limit_min": 150,  # обучение не дольше 2,5 часа',
             '"train_time_limit_min": 90,   # обучение не дольше 1,5 часа')
    .replace('"smoke": False,', '"full_data": True,            # train + val, без валидации\n'
             '    "fixed_threshold": 3.9317187499999937,  # порог NONE из прогона qa_xlmr (выбран на dev)\n'
             '    "smoke": False,')
)
for marker in ['"epochs": 3,', '"evals_per_epoch": 0,', '"full_data": True,', '"fixed_threshold": 3.9317187499999937,',
               '"strict_cleanup": True,', "FacebookAI/xlm-roberta-large"]:
    assert marker in XLMR_QA_FULL_CONFIG, marker

FULL_MD_OVERRIDES = {
    "## Данные": "## Данные\n\nTrain и val уже очищены в `preprocessing.ipynb` и подключены как Kaggle-датасет. "
                 "Здесь в обучение идут **все** размеченные данные: train и val. Валидации нет.",
    "## Обучение": "## Обучение\n\nКаждый шаг печатается loss, lr, норма градиента и размер батча. "
                   "Оценок на dev нет: обучаем ровно 3 эпохи.",
    "## Итог": "## Итог: ответы на test с фиксированным порогом",
}



# ============================================================ train + val, но с dev 10% для ранней остановки и порога

# Полное обучение без отложенной выборки проиграло на test (QA ruRoBERTa: 0.87 против 0.88 у прогона с dev).
# Поэтому здесь val добавляем в train, но 10% объединённых данных оставляем в dev: на нём ранняя остановка и порог.
DATA_TV = DATA + """

if CFG["train_plus_val"]:
    # train + val вместе, из них 10% — dev (со стратификацией по вертикали и наличию цены)
    combined = pd.concat([train_full, val], ignore_index=True)
    train, dev = split_dev(combined, CFG["dev_share"], CFG["seed"])
    if CFG["smoke"]:
        train = train.sample(CFG["smoke_rows"], random_state=0).reset_index(drop=True)
        dev = dev.sample(CFG["smoke_rows"] // 2, random_state=0).reset_index(drop=True)
    log(f"train + val: train {len(train)} диалогов (с ценой {int(train['has_price'].sum())}), "
        f"dev {len(dev)} (с ценой {int(dev['has_price'].sum())}); val целиком внутри train+dev")
"""

REPORT_TV = REPORT + """

def final_report_tv(model, tokenizer, history, eval_history, predict_results):
    # val внутри обучения, поэтому метрика только на dev; порог выбираем на dev
    dev_results = predict_results(model, dev, "dev")
    threshold, dev_f1 = choose_threshold(dev, dev_results)
    dev_predictions = apply_threshold(dev_results, threshold)
    dev_table, _ = f1_by_vertical(dev, dev_predictions)
    log("=" * 70)
    log(f"ИТОГ: макро-F1 на DEV = {dev_f1:.4f} (порог {threshold:.4f}, выбран на этом же dev; val внутри обучения)\\n"
        + dev_table.to_string(index=False))
    log("=" * 70)
    dev_out = dev[["chat_id", "vertical", "target"]].copy()
    dev_out["prediction"] = [dev_predictions[c] for c in dev_out["chat_id"]]
    dev_out["score"] = [dev_results[c][0] for c in dev_out["chat_id"]]
    dev_out["best_span"] = [dev_results[c][1] for c in dev_out["chat_id"]]
    dev_out.to_csv(os.path.join(OUT_DIR, "dev_predictions.csv"), index=False)

    test_results = predict_results(model, test, "test")
    test_predictions = apply_threshold(test_results, threshold)
    answer = pd.DataFrame({"chat_id": test["chat_id"], "target_price": [test_predictions[c] for c in test["chat_id"]]})
    answer.to_csv(os.path.join(OUT_DIR, "answer.csv"), index=False)
    log(f"answer.csv: {len(answer)} строк, из них с ценой {(answer['target_price'] != 'NONE').sum()}")
    test_out = test[["chat_id", "vertical"]].copy()
    test_out["prediction"] = [test_predictions[c] for c in test_out["chat_id"]]
    test_out["score"] = [test_results[c][0] for c in test_out["chat_id"]]
    test_out["best_span"] = [test_results[c][1] for c in test_out["chat_id"]]
    test_out.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"model": CFG["model_name"], "mode": "train + val, dev 10% для ранней остановки и порога",
                   "threshold": threshold, "dev_macro_f1": dev_f1, "dev_by_vertical": dev_table.to_dict(orient="records"),
                   "config": CFG}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "log_history.json"), "w", encoding="utf-8") as f:
        json.dump({"train": history, "eval": eval_history}, f, ensure_ascii=False)
    plot_curves(history, eval_history, os.path.join(OUT_DIR, "loss_curve.png"))

    model_dir = os.path.join(OUT_DIR, "model")
    to_save = unwrap(model).half()
    to_save.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    with open(os.path.join(model_dir, "inference_config.json"), "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "config": CFG,
                   "buyer_prefix": BUYER_PREFIX, "seller_prefix": SELLER_PREFIX}, f, ensure_ascii=False, indent=2)
    log("сохранено в", OUT_DIR, ":", sorted(os.listdir(OUT_DIR)))
    return dev_f1
"""

XLMR_QA_TV_CONFIG = (
    QA_CONFIG
    .replace('"train_time_limit_min": 150,  # обучение не дольше 2,5 часа',
             '"train_time_limit_min": 90,   # обучение не дольше 1,5 часа')
    .replace('"smoke": False,', '"train_plus_val": True,       # val в обучении, dev 10% от train+val\n'
             '    "smoke": False,')
)
for marker in ['"epochs": 3,', '"evals_per_epoch": 2,', '"train_plus_val": True,', '"strict_cleanup": True,',
               '"train_time_limit_min": 90,', "FacebookAI/xlm-roberta-large"]:
    assert marker in XLMR_QA_TV_CONFIG, marker

TV_MD_OVERRIDES = {
    "## Данные": "## Данные\n\nTrain и val уже очищены в `preprocessing.ipynb` и подключены как Kaggle-датасет. "
                 "Здесь train и val объединяются, и 10% объединённых данных уходят в dev: на нём ранняя остановка "
                 "и порог NONE. Отдельной оценки на val нет — он внутри обучения.",
    "## Итог": "## Итог: порог и макро-F1 на dev, ответы на test",
}


# ============================================================ сборка

def build(name, title, intro, config, features, check, model_cell, predict, collate_name, evaluate_name, predict_name,
          report=None, final_code=None, data=None, md_overrides=None):
    if report is None:
        report = REPORT
    if data is None:
        data = DATA
    if final_code is None:
        final_code = (f"val_f1 = final_report(model, tokenizer, history, eval_history, {predict_name})\n"
                      f"log(f\"готово, макро-F1 на val: {{val_f1:.4f}}\")")
    cells = [
        md(f"# {title}\n\n{intro}"),
        md("## Окружение и лог\n\nВсё, что печатается, дублируется в `train_log.txt`."),
        code(SETUP),
        md("Версии пакетов этой среды сохраняем в `requirements.txt`: по нему ноутбук можно повторить "
           "(`pip install -r requirements.txt`)."),
        code(REQUIREMENTS),
        md("## Конфигурация"),
        code(config),
        md("## Данные\n\nTrain и val уже очищены в `preprocessing.ipynb` (общая предобработка для всех моделей) и подключены как Kaggle-датасет. "
           "10% train отделяем в dev: на нём ранняя остановка и порог NONE. Val используется только для итоговой оценки."),
        code(data),
        md("## Метрика\n\nМакро-F1 по вертикалям с точным совпадением текста, как в условии."),
        code(METRIC),
        md("## Признаки"),
        code(BATCHING),
        code(features),
        code(check),
        md("## Модель"),
        code(model_cell),
        md("## Предсказание и декодирование ответа"),
        code(predict),
        md("## Обучение\n\nКаждый шаг печатается loss, lr, норма градиента и размер батча. "
           "Дважды за эпоху — loss и макро-F1 на dev."),
        code(TRAIN_LOOP),
        code(f"history, eval_history = train_model(model, train_features, {collate_name}, {evaluate_name}, CFG)"),
        md("## Итог: порог на dev, макро-F1 на val, ответы на test"),
        code(report),
        code(final_code),
    ]
    if md_overrides:
        # замена текста markdown-ячеек: ключ — начало старого текста, значение — новый текст
        for cell in cells:
            if cell.cell_type != "markdown":
                continue
            for prefix, new_text in md_overrides.items():
                if cell.source.startswith(prefix):
                    cell.source = new_text
    nb = nbformat.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / f"{name}.ipynb")
    print("written", folder / f"{name}.ipynb")


NOTEBOOKS = {
    "bio_mmbert": dict(
        name="bio_mmbert",
        args=(
        "BIO-разметка цены покупателя: mmBERT-base",
        "Модель размечает токены диалога: B — начало цены покупателя, I — продолжение, O — остальное. "
        "Ответ — лучший спан у покупателя, если его уверенность выше порога, иначе NONE.",
        BIO_CONFIG, BIO_FEATURES, BIO_CHECK, BIO_MODEL, BIO_PREDICT,
        "collate_bio", "evaluate_bio", "predict_results_bio",
        ),
        report=REPORT,
    ),
    "qa_xlmr": dict(
        name="qa_xlmr",
        args=(
        "QA (как SQuAD 2.0) для цены покупателя: XLM-RoBERTa-large",
        "Модель получает вопрос «Какую максимальную цену покупатель готов заплатить?» и окно диалога и предсказывает "
        "начало и конец ответа или «ответа нет». Ответ — лучший спан у покупателя, если он лучше «ответа нет» на порог.",
        QA_CONFIG, QA_FEATURES, QA_CHECK, QA_MODEL, QA_PREDICT,
        "collate_qa", "evaluate_qa", "predict_results_qa",
        ),
        report=REPORT,
    ),
    "bio_rurobert": dict(
        name="bio_rurobert",
        args=(
        "BIO-разметка цены покупателя: ruRoBERTa-large",
        "Модель размечает токены диалога: B — начало цены покупателя, I — продолжение, O — остальное. "
        "Ответ — лучший спан у покупателя, если его уверенность выше порога, иначе NONE. "
        "Спан не обрывается посреди слова (исправленное декодирование).",
        RUROBERTA_BIO_CONFIG, BIO_FEATURES, BIO_CHECK, BIO_MODEL, BIO_PREDICT_V2,
        "collate_bio", "evaluate_bio", "predict_results_bio",
        ),
        report=REPORT_V2,
    ),
    "qa_rurobert": dict(
        name="qa_rurobert",
        args=(
        "QA (как SQuAD 2.0) для цены покупателя: ruRoBERTa-large",
        "Модель получает вопрос «Какую максимальную цену покупатель готов заплатить?» и окно диалога и предсказывает "
        "начало и конец ответа или «ответа нет». Ответ — лучший спан у покупателя, если он лучше «ответа нет» на порог.",
        RUROBERTA_QA_CONFIG, QA_FEATURES, QA_CHECK, QA_MODEL, QA_PREDICT,
        "collate_qa", "evaluate_qa", "predict_results_qa",
        ),
        report=REPORT_V2,
    ),
    "bio_rurobert_full": dict(
        name="bio_rurobert_full",
        args=(
        "BIO-разметка цены покупателя: ruRoBERTa-large, обучение на train + val",
        "Финальная модель: та же конфигурация, что в bio_rurobert (val 0.8881), но обучение на всех размеченных "
        "данных — train и val — без валидации. 3 эпохи без ранней остановки, порог NONE 0.6963 взят из прогона с dev.",
        RUROBERTA_BIO_FULL_CONFIG, BIO_FEATURES, BIO_CHECK, BIO_MODEL, BIO_PREDICT_V2,
        "collate_bio", "evaluate_bio", "predict_results_bio",
        ),
        report=REPORT_FULL,
        final_code='final_report_full(model, tokenizer, history, predict_results_bio)\nlog("готово")',
        data=DATA_FULL,
        md_overrides=FULL_MD_OVERRIDES,
    ),
    "qa_rurobert_full": dict(
        name="qa_rurobert_full",
        args=(
        "QA (как SQuAD 2.0) для цены покупателя: ruRoBERTa-large, обучение на train + val",
        "Финальная модель: та же конфигурация, что в qa_rurobert (val 0.8849), но обучение на всех размеченных "
        "данных — train и val — без валидации. 3 эпохи без ранней остановки, порог NONE 8.7197 взят из прогона с dev.",
        RUROBERTA_QA_FULL_CONFIG, QA_FEATURES, QA_CHECK, QA_MODEL, QA_PREDICT,
        "collate_qa", "evaluate_qa", "predict_results_qa",
        ),
        report=REPORT_FULL,
        final_code='final_report_full(model, tokenizer, history, predict_results_qa)\nlog("готово")',
        data=DATA_FULL,
        md_overrides=FULL_MD_OVERRIDES,
    ),
    "qa_xlmr_full": dict(
        name="qa_xlmr_full",
        args=(
        "QA (как SQuAD 2.0) для цены покупателя: XLM-RoBERTa-large, обучение на train + val",
        "Финальная модель: та же конфигурация, что в qa_xlmr (val 0.8888, test 0.88), но обучение на всех размеченных "
        "данных — train и val — без валидации. 3 эпохи без ранней остановки, порог NONE 3.9317 взят из прогона с dev.",
        XLMR_QA_FULL_CONFIG, QA_FEATURES, QA_CHECK, QA_MODEL, QA_PREDICT,
        "collate_qa", "evaluate_qa", "predict_results_qa",
        ),
        report=REPORT_FULL,
        final_code='final_report_full(model, tokenizer, history, predict_results_qa)\nlog("готово")',
        data=DATA_FULL,
        md_overrides=FULL_MD_OVERRIDES,
    ),
    "qa_xlmr_tv": dict(
        name="qa_xlmr_tv",
        args=(
        "QA (как SQuAD 2.0) для цены покупателя: XLM-RoBERTa-large, train + val с dev 10%",
        "Конфигурация как в qa_xlmr (val 0.8888, test 0.88), но в обучение добавлен val. 10% объединённых данных — dev "
        "для ранней остановки и порога NONE: полное обучение без dev проиграло на test.",
        XLMR_QA_TV_CONFIG, QA_FEATURES, QA_CHECK, QA_MODEL, QA_PREDICT,
        "collate_qa", "evaluate_qa", "predict_results_qa",
        ),
        report=REPORT_TV,
        final_code='dev_f1 = final_report_tv(model, tokenizer, history, eval_history, predict_results_qa)\n'
                   'log(f"готово, макро-F1 на dev: {dev_f1:.4f}")',
        data=DATA_TV,
        md_overrides=TV_MD_OVERRIDES,
    ),
}


if __name__ == "__main__":
    # python kaggle/build_notebooks.py [имена ноутбуков]; без имён собираются все
    import sys
    names = sys.argv[1:]
    if not names:
        names = list(NOTEBOOKS)
    for notebook_name in names:
        spec = NOTEBOOKS[notebook_name]
        build(spec["name"], *spec["args"], report=spec["report"],
              final_code=spec.get("final_code"), data=spec.get("data"), md_overrides=spec.get("md_overrides"))
