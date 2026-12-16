"""Собирает ноутбук kaggle/llm_qwen/llm_qwen.ipynb: дообучение Qwen/Qwen3-4B-Base с rsLoRA на генерацию ответа.

Общие части (данные, метрика, батчи, отчёт, requirements) берутся из build_notebooks.py.
Запуск из корня проекта:  python kaggle/build_llm_notebook.py
"""
import nbformat

from build_notebooks import BATCHING, DATA, METRIC, REPORT, REQUIREMENTS, ROOT, SETUP, TRAIN_LOOP, code, md

# --- установка пакетов до импорта transformers: нужна поддержка qwen3 и peft
LLM_INSTALL = r'''
import importlib.util
import os
import subprocess
import sys


def pip_install(*packages):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *packages], check=True)


# Проверяем файлы пакета, не импортируя transformers: после импорта обновлять его в этом процессе уже поздно
transformers_dir = os.path.dirname(importlib.util.find_spec("transformers").origin)
if not os.path.isdir(os.path.join(transformers_dir, "models", "qwen3")):
    pip_install("transformers>=5.0")
if importlib.util.find_spec("peft") is None:
    pip_install("peft")

# В образе Kaggle старый torchao (0.10), а peft при создании LoRA падает, если torchao старше 0.16.
# torchao нам не нужен, поэтому удаляем его (обновлять опаснее: новый torchao может потребовать другой torch).
import importlib.metadata
try:
    torchao_version = importlib.metadata.version("torchao")
except importlib.metadata.PackageNotFoundError:
    torchao_version = None
if torchao_version is not None:
    major, minor = torchao_version.split(".")[:2]
    if (int(major), int(minor)) < (0, 16):
        print("удаляем несовместимый с peft torchao", torchao_version, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
'''

LLM_SETUP = SETUP.replace(
    "from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup",
    "from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup\n"
    "import peft\n"
    "from types import SimpleNamespace",
)
assert LLM_SETUP != SETUP

LLM_REQUIREMENTS = REQUIREMENTS.replace('"safetensors", "huggingface-hub",', '"safetensors", "huggingface-hub", "peft",')
assert LLM_REQUIREMENTS != REQUIREMENTS

# --- цикл обучения: оптимизируем и сохраняем только обучаемые параметры (LoRA), а не всю модель на 4,7 млрд
LLM_TRAIN_LOOP = TRAIN_LOOP.replace(
    "    for name, param in model.named_parameters():\n        if any(word in name for word in no_decay):",
    "    for name, param in model.named_parameters():\n        if not param.requires_grad:\n            continue\n"
    "        if any(word in name for word in no_decay):",
).replace(
    "best_state = {k: v.detach().to(\"cpu\").clone() for k, v in unwrap(model).state_dict().items()}",
    "best_state = {}\n"
    "                    for name, param in unwrap(model).named_parameters():\n"
    "                        if param.requires_grad:\n"
    "                            best_state[name] = param.detach().to(\"cpu\").clone()",
).replace(
    "unwrap(model).load_state_dict(best_state)",
    "unwrap(model).load_state_dict(best_state, strict=False)",
).replace(
    "grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg[\"max_grad_norm\"])",
    "grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg[\"max_grad_norm\"])",
)
# fp16 на T4 для модели, обученной в bf16: если loss долго NaN/inf — останавливаемся, а не жжём GPU-часы
LLM_TRAIN_LOOP = LLM_TRAIN_LOOP.replace(
    "            loss_value = float(loss.item())\n",
    "            loss_value = float(loss.item())\n"
    "            if math.isfinite(loss_value):\n"
    "                bad_loss_steps = 0\n"
    "            else:\n"
    "                bad_loss_steps += 1\n"
    "                if bad_loss_steps >= 20:\n"
    "                    log(\"остановка: loss NaN/inf 20 шагов подряд (переполнение fp16)\")\n"
    "                    stop = True\n",
).replace(
    "    stop = False\n",
    "    stop = False\n    bad_loss_steps = 0\n",
)
assert "bad_loss_steps >= 20" in LLM_TRAIN_LOOP

# Расписание lr под бюджет времени: после 20 шагов меряем скорость и пересчитываем, сколько шагов успеем.
# lr линейно доходит до нуля к последнему запланированному шагу; две оценки на dev — на середине и в конце плана.
LLM_TRAIN_LOOP = LLM_TRAIN_LOOP.replace(
    "    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)\n",
    "    plan = {\"total\": total_steps, \"eval_steps\": {total_steps // 2, total_steps}}\n"
    "\n"
    "    def lr_factor(current_step):\n"
    "        if current_step < warmup_steps:\n"
    "            return (current_step + 1) / max(1, warmup_steps)\n"
    "        remaining = plan[\"total\"] - current_step\n"
    "        return max(0.0, remaining / max(1, plan[\"total\"] - warmup_steps))\n"
    "\n"
    "    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)\n",
).replace(
    "            step += 1\n",
    "            step += 1\n"
    "            if step == cfg[\"plan_after_steps\"]:\n"
    "                seconds_per_step = (time.time() - train_start) / step\n"
    "                seconds_left = cfg[\"train_time_limit_min\"] * 60 - (time.time() - train_start)\n"
    "                steps_fit = int(seconds_left * cfg[\"plan_safety\"] / seconds_per_step)\n"
    "                plan[\"total\"] = max(step + 1, min(total_steps, step + steps_fit))\n"
    "                plan[\"eval_steps\"] = {plan[\"total\"] // 2, plan[\"total\"]}\n"
    "                log(f\"план по времени: {seconds_per_step:.1f} с/шаг, успеем {plan['total']} из {total_steps} шагов \"\n"
    "                    f\"({100 * plan['total'] / total_steps:.0f}% эпохи), оценки на шагах {sorted(plan['eval_steps'])}\")\n",
).replace(
    "            if batch_number in eval_points:\n",
    "            if step in plan[\"eval_steps\"]:\n",
).replace(
    "            minutes = (time.time() - train_start) / 60\n",
    "            if step >= plan[\"total\"]:\n"
    "                log(f\"план выполнен: {step} шагов\")\n"
    "                stop = True\n"
    "            minutes = (time.time() - train_start) / 60\n",
)
assert "plan_after_steps" in LLM_TRAIN_LOOP
assert "if step in plan[\"eval_steps\"]:" in LLM_TRAIN_LOOP
assert "план выполнен" in LLM_TRAIN_LOOP
assert "LambdaLR" in LLM_TRAIN_LOOP
assert LLM_TRAIN_LOOP.count("if not param.requires_grad") == 1
assert "strict=False" in LLM_TRAIN_LOOP
assert "if param.requires_grad:" in LLM_TRAIN_LOOP
assert "p.requires_grad]" in LLM_TRAIN_LOOP

LLM_CONFIG = r'''
CFG = {
    "model_name": "Qwen/Qwen3-4B-Base",  # Qwen3.5-4B на T4 слишком медленный (линейное внимание без быстрых ядер)
    "max_prompt_tokens": 1024,    # диалог длиннее обрезаем с конца
    "max_answer_tokens": 16,      # target не длиннее 26 символов
    "lora_r": 32,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "use_rslora": True,           # rsLoRA: масштаб alpha / sqrt(r) вместо alpha / r
    "lr": 2e-4,
    "weight_decay": 0.0,
    "warmup": 0.03,
    "epochs": 1,
    "max_tokens": 4096,           # токенов в батче (одна GPU)
    "max_batch": 16,
    "max_grad_norm": 1.0,
    "evals_per_epoch": 2,
    "patience": 3,
    "dev_eval_rows": 300,         # F1 на dev во время обучения — на подвыборке, генерация дорогая
    "gen_batch": 48,
    "gen_max_tokens": 8192,       # токенов промптов в батче генерации: иначе на длинных диалогах не хватает памяти
    "train_time_limit_min": 70,   # весь ноутбук не дольше 2 часов: 70 мин обучение, остальное загрузка и генерация
    "plan_after_steps": 20,       # после стольких шагов меряем скорость и подгоняем расписание lr под время
    "plan_safety": 0.85,          # запас на две оценки на dev во время обучения
    "dev_share": 0.1,
    "seed": 42,
    "smoke": False,
    "smoke_rows": 120,
    "strict_cleanup": False,
}
if not ON_KAGGLE:
    # локальная проверка кода: маленькая случайная модель той же архитектуры с настоящим токенизатором
    CFG.update({"smoke": True, "max_prompt_tokens": 256, "max_tokens": 2048, "lr": 1e-3, "dev_eval_rows": 40, "gen_batch": 8,
                "plan_after_steps": 3, "train_time_limit_min": 0.5})

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
log("CFG:", json.dumps(CFG, ensure_ascii=False))
'''

LLM_FEATURES = r'''
tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
log("токенизатор:", type(tokenizer).__name__, "| словарь", len(tokenizer), "| pad", tokenizer.pad_token_id,
    "| eos", tokenizer.eos_token_id)

PROMPT_HEAD = "Диалог покупателя и продавца на Авито:\n"
PROMPT_TAIL = ("\n\nКакую максимальную цену покупатель сам предложил или назвал приемлемой? "
               "Ответь точной цитатой суммы из реплик покупателя или NONE, если своей суммы он не назвал.\nОтвет: ")
HEAD_IDS = tokenizer(PROMPT_HEAD, add_special_tokens=False)["input_ids"]
TAIL_IDS = tokenizer(PROMPT_TAIL, add_special_tokens=False)["input_ids"]
NONE_FIRST_TOKEN = tokenizer("NONE", add_special_tokens=False)["input_ids"][0]


def build_prompt(text):
    # Промпт: шапка + диалог (обрезанный до max_prompt_tokens) + вопрос.
    # Возвращает токены промпта и номер последнего символа диалога, который в промпт попал.
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    dialog_ids = encoding["input_ids"]
    budget = CFG["max_prompt_tokens"] - len(HEAD_IDS) - len(TAIL_IDS)
    if len(dialog_ids) > budget:
        dialog_ids = dialog_ids[:budget]
        kept_chars = encoding["offset_mapping"][budget - 1][1]
    else:
        kept_chars = len(text)
    return HEAD_IDS + dialog_ids + TAIL_IDS, kept_chars


def make_llm_features(df):
    # Промпт + ответ + eos. Loss считаем только по ответу (labels = -100 на промпте).
    features = []
    lost = 0
    for row_index in range(len(df)):
        prompt_ids, kept_chars = build_prompt(df.at[row_index, "text"])
        target = df.at[row_index, "target"]
        spans = df.at[row_index, "spans"]
        if target != "NONE" and all(start >= kept_chars for start, _ in spans):
            lost += 1   # цена осталась за обрезкой: такой пример научит модель выдумывать, пропускаем
            continue
        answer_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        features.append({"row_index": row_index, "input_ids": prompt_ids + answer_ids,
                         "labels": [-100] * len(prompt_ids) + answer_ids})
    log(f"примеров: {len(features)}, пропущено из-за обрезки длинного диалога: {lost}")
    return features


def collate_llm(batch_features):
    # Для обучения паддинг справа: он не влияет на токены до него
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


train_features = make_llm_features(train)
dev_features = make_llm_features(dev)
lengths = np.array([len(f["input_ids"]) for f in train_features])
log("длина примера в токенах: медиана", int(np.median(lengths)), "| 99%", int(np.percentile(lengths, 99)),
    "| макс", int(lengths.max()))
log("пример промпта и ответа:\n" + tokenizer.decode(train_features[0]["input_ids"]))
'''

LLM_CHECK = r'''
# Проверка: ответ, восстановленный из токенов меток, совпадает с target
exact = 0
for f in train_features:
    answer_ids = [t for t in f["labels"] if t != -100 and t != tokenizer.eos_token_id]
    if tokenizer.decode(answer_ids) == train.at[f["row_index"], "target"]:
        exact += 1
log(f"ответ из меток совпадает с target: {exact}/{len(train_features)}")
'''

LLM_MODEL = r'''
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

if CFG["smoke"]:
    config = AutoConfig.from_pretrained(CFG["model_name"])
    if hasattr(config, "text_config"):
        config = config.text_config
    config.hidden_size = 64
    config.intermediate_size = 128
    config.num_hidden_layers = 4
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:4]
    config.num_attention_heads = 2
    config.num_key_value_heads = 1
    config.head_dim = 32
    base_model = AutoModelForCausalLM.from_config(config)
else:
    # T4 не умеет bf16, поэтому веса в fp16; обучаются только адаптеры LoRA (в fp32)
    base_model = AutoModelForCausalLM.from_pretrained(CFG["model_name"], dtype=torch.float16, attn_implementation="sdpa")
log("базовая модель:", type(base_model).__name__, "| слоёв:", base_model.config.num_hidden_layers,
    "| hidden:", base_model.config.hidden_size, "| словарь:", base_model.config.vocab_size)

base_model.config.use_cache = False
base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base_model.enable_input_require_grads()

lora_config = LoraConfig(
    r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"],
    use_rslora=CFG["use_rslora"], target_modules="all-linear", task_type="CAUSAL_LM",
)
peft_model = get_peft_model(base_model, lora_config)
for name, param in peft_model.named_parameters():
    if param.requires_grad:
        param.data = param.data.float()

trainable = 0
total = 0
for param in peft_model.parameters():
    total += param.numel()
    if param.requires_grad:
        trainable += param.numel()
log(f"параметров всего {total / 1e6:.1f}M, обучаемых (LoRA) {trainable / 1e6:.2f}M ({100 * trainable / total:.2f}%)")


class AnswerOnlyLM(torch.nn.Module):
    # Считает loss только по токенам ответа. Логиты по всему словарю (248 тыс.) для всех позиций
    # батча заняли бы гигабайты, поэтому lm_head применяем только к позициям ответа.
    def __init__(self, peft_model):
        super().__init__()
        self.peft_model = peft_model

    def forward(self, input_ids, attention_mask, labels):
        causal_lm = self.peft_model.get_base_model()
        hidden = causal_lm.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        shift_hidden = hidden[:, :-1]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        logits = causal_lm.lm_head(shift_hidden[mask]).float()
        loss = torch.nn.functional.cross_entropy(logits, shift_labels[mask])
        return SimpleNamespace(loss=loss)

    def save_pretrained(self, path, **kwargs):
        self.peft_model.save_pretrained(path)


model = AnswerOnlyLM(peft_model)
model.to(DEVICE)   # одна GPU: копировать 4 млрд параметров на вторую GPU каждый шаг (DataParallel) слишком дорого
log(f"модель на {DEVICE}, память {gpu_memory()}")
'''

LLM_PREDICT = r'''
@torch.no_grad()
def dev_loss(model, features):
    model.eval()
    lengths = [len(f["input_ids"]) for f in features]
    batches = make_batches(lengths, CFG["max_tokens"], CFG["max_batch"], False, 0)
    total = 0.0
    for batch_indices in batches:
        batch = collate_llm([features[i] for i in batch_indices])
        for key in batch:
            batch[key] = batch[key].to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            total += float(model(**batch).loss.item()) * len(batch_indices)
    return total / max(1, len(features))


def postprocess(generated, text, buyer_ranges):
    # Берём первую строку ответа. Ответ должен дословно стоять в репликах покупателя, иначе модель его выдумала.
    answer = clean_answer(generated.split("\n")[0])
    if answer == "" or answer.upper() == "NONE":
        return "", "none"
    for start, end in buyer_ranges:
        if answer in text[start:end]:
            return answer, "ok"
    return "", "not_in_buyer_text"


@torch.no_grad()
def generate_answers(model, df, name):
    # Жадная генерация. Оценка уверенности = 1 - p(первый токен ответа = «NONE»).
    model.eval()
    peft_model = model.peft_model
    peft_model.config.use_cache = True
    prompts = []
    for text in df["text"]:
        prompt_ids, _ = build_prompt(text)
        prompts.append(prompt_ids)
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    # батчи по числу токенов промптов: длинные диалоги идут маленькими батчами
    batches = make_batches([len(p) for p in prompts], CFG["gen_max_tokens"], CFG["gen_batch"], False, 0)
    results = {}
    status_counts = {}
    done = 0
    for batch_number, indices in enumerate(batches):
        max_len = max(len(prompts[i]) for i in indices)
        input_ids = []
        attention_mask = []
        for i in indices:
            pad = max_len - len(prompts[i])
            input_ids.append([tokenizer.pad_token_id] * pad + prompts[i])   # для генерации паддинг слева
            attention_mask.append([0] * pad + [1] * len(prompts[i]))
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            output = peft_model.generate(
                input_ids=torch.tensor(input_ids, device=DEVICE),
                attention_mask=torch.tensor(attention_mask, device=DEVICE),
                max_new_tokens=CFG["max_answer_tokens"], do_sample=False,
                output_scores=True, return_dict_in_generate=True,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        first_probs = torch.softmax(output.scores[0].float(), dim=-1)[:, NONE_FIRST_TOKEN].cpu().numpy()
        for row, i in enumerate(indices):
            generated = tokenizer.decode(output.sequences[row, max_len:], skip_special_tokens=True)
            answer, status = postprocess(generated, df.at[i, "text"], df.at[i, "buyer_ranges"])
            status_counts[status] = status_counts.get(status, 0) + 1
            results[df.at[i, "chat_id"]] = (1.0 - float(first_probs[row]), answer)
        done += len(indices)
        if batch_number % 20 == 0:
            log(f"генерация {name}: {done}/{len(prompts)}")
    peft_model.config.use_cache = False
    log(f"генерация {name}: готово, ответы: {status_counts}")
    return results


def evaluate_llm(model):
    loss = dev_loss(model, dev_features)
    subset = dev.sample(min(CFG["dev_eval_rows"], len(dev)), random_state=0).reset_index(drop=True)
    results = generate_answers(model, subset, "dev-подвыборка")
    threshold, f1 = choose_threshold(subset, results)
    table, _ = f1_by_vertical(subset, apply_threshold(results, threshold))
    return loss, f1, table


def predict_results_llm(model, df, name):
    return generate_answers(model, df, name)
'''


def build():
    cells = [
        md("# Генерация цены покупателя: Qwen3-4B-Base + rsLoRA\n\n"
           "Модель читает диалог и вопрос и пишет ответ — точную цитату цены из реплик покупателя или `NONE`. "
           "Дообучаем адаптеры rsLoRA на всех линейных слоях; веса модели заморожены в fp16."),
        md("## Окружение и лог\n\nВсё, что печатается, дублируется в `train_log.txt`."),
        code(LLM_INSTALL),
        code(LLM_SETUP),
        md("Версии пакетов этой среды сохраняем в `requirements.txt`: по нему ноутбук можно повторить "
           "(`pip install -r requirements.txt`)."),
        code(LLM_REQUIREMENTS),
        md("## Конфигурация"),
        code(LLM_CONFIG),
        md("## Данные\n\nTrain и val уже очищены в `preprocessing.ipynb` (общая предобработка для всех моделей) и подключены как Kaggle-датасет. "
           "10% train отделяем в dev: на нём ранняя остановка и порог NONE. Val используется только для итоговой оценки."),
        code(DATA),
        md("## Метрика\n\nМакро-F1 по вертикалям с точным совпадением текста, как в условии."),
        code(METRIC),
        md("## Признаки: промпт и ответ"),
        code(BATCHING),
        code(LLM_FEATURES),
        code(LLM_CHECK),
        md("## Модель: Qwen3-4B-Base + rsLoRA"),
        code(LLM_MODEL),
        md("## Генерация ответа"),
        code(LLM_PREDICT),
        md("## Обучение\n\nКаждый шаг печатается loss, lr, норма градиента и размер батча. "
           "Дважды за эпоху — loss на dev и макро-F1 на подвыборке dev."),
        code(LLM_TRAIN_LOOP),
        code("history, eval_history = train_model(model, train_features, collate_llm, evaluate_llm, CFG)"),
        md("## Итог: порог на dev, макро-F1 на val, ответы на test"),
        code(REPORT),
        code("val_f1 = final_report(model, tokenizer, history, eval_history, predict_results_llm)\n"
             "log(f\"готово, макро-F1 на val: {val_f1:.4f}\")"),
    ]
    nb = nbformat.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    folder = ROOT / "llm_qwen"
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / "llm_qwen.ipynb")
    print("written", folder / "llm_qwen.ipynb")


if __name__ == "__main__":
    build()
