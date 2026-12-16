"""Собирает ноутбук kaggle/llm_qwen_cot/llm_qwen_cot.ipynb: Qwen/Qwen3-4B-Base + rsLoRA с рассуждением перед ответом.

Идея из статьи «A Reasoning Paradigm for Named Entity Recognition» (ReasoningNER, AAAI-26): модель сначала пишет
короткое проверяемое рассуждение, потом ответ. Рассуждение строим автоматически из разметки:
числа в репликах покупателя -> цитата с ценой покупателя -> ответ. Этап GRPO из статьи в этот запуск не входит.

Запуск из корня проекта:  python kaggle/build_llm_cot_notebook.py
"""
import nbformat

from build_llm_notebook import LLM_CONFIG, LLM_INSTALL, LLM_MODEL, LLM_PREDICT, LLM_REQUIREMENTS, LLM_SETUP, LLM_TRAIN_LOOP
from build_notebooks import BATCHING, DATA, METRIC, REPORT_V2, ROOT, code, md

COT_CONFIG = (
    LLM_CONFIG
    .replace('"max_answer_tokens": 16,      # target не длиннее 26 символов',
             '"max_answer_tokens": 96,      # рассуждение (числа, цитата) + ответ')
    .replace('"gen_batch": 48,', '"gen_batch": 32,')
    .replace('"train_time_limit_min": 70,   # весь ноутбук не дольше 2 часов: 70 мин обучение, остальное загрузка и генерация',
             '"train_time_limit_min": 90,   # обучение не дольше 1,5 часа')
    .replace('"max_prompt_tokens": 1024,    # диалог длиннее обрезаем с конца',
             '"max_prompt_tokens": 1024,    # диалог длиннее обрезаем с конца\n'
             '    "max_listed_numbers": 8,      # сколько чисел покупателя перечисляем в рассуждении\n'
             '    "quote_width": 40,            # символов цитаты слева и справа от цены')
)
for marker in ['"max_answer_tokens": 96,', '"gen_batch": 32,', '"train_time_limit_min": 90,', '"max_listed_numbers": 8,']:
    assert marker in COT_CONFIG, marker

COT_FEATURES = r'''
tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
log("токенизатор:", type(tokenizer).__name__, "| словарь", len(tokenizer), "| pad", tokenizer.pad_token_id,
    "| eos", tokenizer.eos_token_id)

PROMPT_HEAD = "Диалог покупателя и продавца на Авито:\n"
PROMPT_TAIL = ("\n\nКакую максимальную цену покупатель сам предложил или назвал приемлемой? "
               "Сначала выпиши числа из реплик покупателя и найди его цену, затем дай ответ: "
               "точную цитату суммы или NONE, если своей суммы он не назвал.\n")
HEAD_IDS = tokenizer(PROMPT_HEAD, add_special_tokens=False)["input_ids"]
TAIL_IDS = tokenizer(PROMPT_TAIL, add_special_tokens=False)["input_ids"]

# Эмодзи записаны кодами «😀», метки — «<PERSON_NAME-#0>»: в них есть цифры, но это не числа
ESCAPED_EMOJI_RE = re.compile(r"\\u[0-9A-Fa-f]{4}")
TOKEN_RE = re.compile(r"<[A-Z_]+(?:-#\d+)?>")
NUMBER_RE = re.compile(r"\d+(?:[., ]\d+)*")


def clean_text(text):
    text = ESCAPED_EMOJI_RE.sub(" ", text)
    text = TOKEN_RE.sub(" ", text)
    return text


def buyer_numbers(text, buyer_ranges):
    # Все числа из реплик покупателя по порядку, без повторов
    numbers = []
    for start, end in buyer_ranges:
        for match in NUMBER_RE.finditer(clean_text(text[start:end])):
            number = match.group().strip()
            if number not in numbers:
                numbers.append(number)
    return numbers[:CFG["max_listed_numbers"]]


def quote_around(text, buyer_ranges, span_start, span_end):
    # Кусок реплики покупателя вокруг цены, не выходя за границы реплики
    for range_start, range_end in buyer_ranges:
        if range_start <= span_start < range_end:
            left = max(range_start, span_start - CFG["quote_width"])
            right = min(range_end, span_end + CFG["quote_width"])
            quote = text[left:right].replace("\n", " ").strip()
            if left > range_start:
                quote = "…" + quote
            if right < range_end:
                quote = quote + "…"
            return quote
    return text[span_start:span_end]


def build_rationale(text, buyer_ranges, spans, target):
    # Рассуждение, которое по построению обосновывает ответ (как шаг валидации в статье)
    numbers = buyer_numbers(text, buyer_ranges)
    if numbers:
        line_numbers = "Числа покупателя: " + "; ".join(numbers)
    else:
        line_numbers = "Числа покупателя: нет"
    if target == "NONE":
        line_price = "Цена покупателя: не названа"
    else:
        span_start, span_end = spans[0]
        line_price = f"Цена покупателя: «{quote_around(text, buyer_ranges, span_start, span_end)}» → {target}"
    return f"{line_numbers}\n{line_price}\nОтвет: {target}"


def build_prompt(text):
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
    # Промпт + рассуждение + ответ + eos. Loss — по рассуждению и ответу (labels = -100 на промпте).
    features = []
    lost = 0
    for row_index in range(len(df)):
        text = df.at[row_index, "text"]
        prompt_ids, kept_chars = build_prompt(text)
        target = df.at[row_index, "target"]
        spans = df.at[row_index, "spans"]
        if target != "NONE" and all(start >= kept_chars for start, _ in spans):
            lost += 1   # цена осталась за обрезкой: такой пример научит модель выдумывать, пропускаем
            continue
        rationale = build_rationale(text, df.at[row_index, "buyer_ranges"], spans, target)
        completion_ids = tokenizer(rationale, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        features.append({"row_index": row_index, "input_ids": prompt_ids + completion_ids,
                         "labels": [-100] * len(prompt_ids) + completion_ids})
    log(f"примеров: {len(features)}, пропущено из-за обрезки длинного диалога: {lost}")
    return features


def collate_llm(batch_features):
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
completion_lengths = np.array([sum(1 for t in f["labels"] if t != -100) for f in train_features])
log("длина примера в токенах: медиана", int(np.median(lengths)), "| 99%", int(np.percentile(lengths, 99)),
    "| макс", int(lengths.max()))
log("длина рассуждения+ответа в токенах: медиана", int(np.median(completion_lengths)),
    "| 99%", int(np.percentile(completion_lengths, 99)), "| макс", int(completion_lengths.max()))
for k in range(3):
    f = train_features[k]
    completion = [t for t in f["labels"] if t != -100]
    log(f"пример рассуждения {k + 1} (target {train.at[f['row_index'], 'target']!r}):\n" + tokenizer.decode(completion))
'''

COT_CHECK = r'''
# Проверка: ответ, разобранный из рассуждения в метках, совпадает с target
def parse_answer(generated):
    if "Ответ:" not in generated:
        return None
    return generated.split("Ответ:")[-1].split("\n")[0].strip()


exact = 0
for f in train_features:
    completion = [t for t in f["labels"] if t != -100 and t != tokenizer.eos_token_id]
    if parse_answer(tokenizer.decode(completion)) == train.at[f["row_index"], "target"]:
        exact += 1
log(f"ответ из рассуждения в метках совпадает с target: {exact}/{len(train_features)}")
too_long = int((completion_lengths > CFG["max_answer_tokens"]).sum())
log(f"рассуждений длиннее max_answer_tokens ({CFG['max_answer_tokens']}): {too_long}")
'''

COT_PREDICT = LLM_PREDICT.split("def postprocess(")[0] + r'''
from transformers import LogitsProcessor, LogitsProcessorList

NONE_TOKEN_IDS = sorted({tokenizer("NONE", add_special_tokens=False)["input_ids"][0],
                         tokenizer(" NONE", add_special_tokens=False)["input_ids"][0]})


class NoneProbabilityRecorder(LogitsProcessor):
    # На каждом шаге генерации запоминает вероятность того, что следующий токен — начало «NONE».
    # Полные логиты по словарю (248 тыс.) не храним — только одно число на пример и шаг.
    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        probs = torch.softmax(scores.float(), dim=-1)[:, NONE_TOKEN_IDS].sum(dim=-1)
        self.steps.append(probs.cpu())
        return scores


def answer_step(generated_ids):
    # Номер шага генерации, на котором модель начала писать ответ (сразу после «Ответ:»)
    for step in range(1, len(generated_ids) + 1):
        prefix = tokenizer.decode(generated_ids[:step], skip_special_tokens=True)
        if prefix.rstrip().endswith("Ответ:"):
            return step
    return None


def postprocess(generated, text, buyer_ranges):
    # Берём строку после «Ответ:». Ответ должен дословно стоять в репликах покупателя, иначе модель его выдумала.
    raw = parse_answer(generated)
    if raw is None:
        return "", "no_answer_line"
    answer = clean_answer(raw)
    if answer == "" or answer.upper() == "NONE":
        return "", "none"
    for start, end in buyer_ranges:
        if answer in text[start:end]:
            return answer, "ok"
    return "", "not_in_buyer_text"


@torch.no_grad()
def generate_answers(model, df, name):
    # Жадная генерация рассуждения и ответа. Уверенность = 1 - p(«NONE») на первом токене ответа.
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
    examples_logged = 0
    done = 0
    for batch_number, indices in enumerate(batches):
        max_len = max(len(prompts[i]) for i in indices)
        input_ids = []
        attention_mask = []
        for i in indices:
            pad = max_len - len(prompts[i])
            input_ids.append([tokenizer.pad_token_id] * pad + prompts[i])   # для генерации паддинг слева
            attention_mask.append([0] * pad + [1] * len(prompts[i]))
        recorder = NoneProbabilityRecorder()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            sequences = peft_model.generate(
                input_ids=torch.tensor(input_ids, device=DEVICE),
                attention_mask=torch.tensor(attention_mask, device=DEVICE),
                max_new_tokens=CFG["max_answer_tokens"], do_sample=False,
                logits_processor=LogitsProcessorList([recorder]),
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        for row, i in enumerate(indices):
            generated_ids = sequences[row, max_len:].tolist()
            generated = tokenizer.decode(generated_ids, skip_special_tokens=True)
            answer, status = postprocess(generated, df.at[i, "text"], df.at[i, "buyer_ranges"])
            status_counts[status] = status_counts.get(status, 0) + 1
            step = answer_step(generated_ids)
            if step is not None and step < len(recorder.steps):
                score = 1.0 - float(recorder.steps[step][row])
            else:
                score = 0.0
            results[df.at[i, "chat_id"]] = (score, answer)
            if examples_logged < 3:
                examples_logged += 1
                log(f"пример генерации {name} (target {df.at[i, 'target']!r}, уверенность {score:.3f}):\n{generated}")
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
assert "def dev_loss(" in COT_PREDICT


def build():
    cells = [
        md("# Цена покупателя с рассуждением: Qwen3-4B-Base + rsLoRA (идея ReasoningNER)\n\n"
           "По статье «A Reasoning Paradigm for Named Entity Recognition» (AAAI-26): модель сначала пишет короткое "
           "проверяемое рассуждение, затем ответ. Рассуждение строим автоматически из разметки — числа в репликах "
           "покупателя, цитата с его ценой, ответ — поэтому оно всегда обосновывает ответ (как шаг валидации в статье). "
           "Этап GRPO из статьи в этот запуск не входит. Обучение не дольше 90 минут."),
        md("## Окружение и лог\n\nВсё, что печатается, дублируется в `train_log.txt`."),
        code(LLM_INSTALL),
        code(LLM_SETUP),
        md("Версии пакетов этой среды сохраняем в `requirements.txt`: по нему ноутбук можно повторить "
           "(`pip install -r requirements.txt`)."),
        code(LLM_REQUIREMENTS),
        md("## Конфигурация"),
        code(COT_CONFIG),
        md("## Данные\n\nTrain и val уже очищены в `preprocessing.ipynb` (общая предобработка для всех моделей) и подключены как Kaggle-датасет. "
           "10% train отделяем в dev: на нём ранняя остановка и порог NONE. Val используется только для итоговой оценки."),
        code(DATA),
        md("## Метрика\n\nМакро-F1 по вертикалям с точным совпадением текста, как в условии."),
        code(METRIC),
        md("## Признаки: промпт, рассуждение и ответ"),
        code(BATCHING),
        code(COT_FEATURES),
        code(COT_CHECK),
        md("## Модель: Qwen3-4B-Base + rsLoRA"),
        code(LLM_MODEL),
        md("## Генерация рассуждения и ответа"),
        code(COT_PREDICT),
        md("## Обучение\n\nКаждый шаг печатается loss, lr, норма градиента и размер батча. "
           "Расписание lr подгоняется под 90 минут; две оценки на dev — на середине и в конце."),
        code(LLM_TRAIN_LOOP),
        code("history, eval_history = train_model(model, train_features, collate_llm, evaluate_llm, CFG)"),
        md("## Итог: порог на dev, макро-F1 на val, ответы на test"),
        code(REPORT_V2),
        code("val_f1 = final_report(model, tokenizer, history, eval_history, predict_results_llm)\n"
             "log(f\"готово, макро-F1 на val: {val_f1:.4f}\")"),
    ]
    nb = nbformat.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    folder = ROOT / "llm_qwen_cot"
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / "llm_qwen_cot.ipynb")
    print("written", folder / "llm_qwen_cot.ipynb")


if __name__ == "__main__":
    build()
