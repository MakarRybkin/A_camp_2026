"""Собирает ноутбук kaggle/llm_qwen_infer/llm_qwen_infer.ipynb: воспроизведение answer.csv лучшего решения
(Qwen3-4B-Base + rsLoRA, llm_qwen) только инференсом, без обучения, и сверка с отправленным answer.csv.

Код промпта, генерации и пост-обработки берётся из тех же строк, что и в обучающем ноутбуке.
Запуск из корня проекта:  python kaggle/build_llm_infer_notebook.py
"""
import nbformat

from build_llm_notebook import LLM_FEATURES, LLM_INSTALL, LLM_PREDICT, LLM_REQUIREMENTS, LLM_SETUP
from build_notebooks import BATCHING, DATA, METRIC, ROOT, code, md

PATHS = r'''
# Где лежат адаптер LoRA (с inference_config.json) и отправленный answer.csv для сверки
if ON_KAGGLE:
    ADAPTER_DIR = os.path.dirname(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)[0])
    REFERENCE_ANSWER = glob.glob("/kaggle/input/**/answer_llm_qwen.csv", recursive=True)[0]
else:
    ADAPTER_DIR = "../llm_qwen/output/model"
    REFERENCE_ANSWER = "../llm_qwen/output/answer.csv"

# Конфигурация и порог NONE — ровно те, что были при обучении (сохранены вместе с адаптером)
with open(os.path.join(ADAPTER_DIR, "inference_config.json"), encoding="utf-8") as f:
    inference_config = json.load(f)
CFG = inference_config["config"]
CFG["smoke"] = False
THRESHOLD = inference_config["threshold"]
log("адаптер:", ADAPTER_DIR, "| порог NONE:", THRESHOLD)
log("CFG:", json.dumps(CFG, ensure_ascii=False))
'''

MODEL = r'''
from transformers import AutoModelForCausalLM
from peft import PeftModel

# T4 не умеет bf16: базовая модель в fp16, как при обучении
base_model = AutoModelForCausalLM.from_pretrained(CFG["model_name"], dtype=torch.float16, attn_implementation="sdpa")
peft_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
# При обучении адаптеры были в fp32; сохранены в fp16 — возвращаем fp32, чтобы вычисления шли так же
for name, param in peft_model.named_parameters():
    if "lora_" in name:
        param.data = param.data.float()


class AnswerOnlyLM(torch.nn.Module):
    # Та же обёртка, что при обучении: generate_answers обращается к model.peft_model
    def __init__(self, peft_model):
        super().__init__()
        self.peft_model = peft_model


model = AnswerOnlyLM(peft_model)
model.to(DEVICE)
model.eval()
log(f"модель загружена на {DEVICE}, память {gpu_memory()}")
'''

INFER = r'''
test_results = generate_answers(model, test, "test")
test_predictions = apply_threshold(test_results, THRESHOLD)
answer = pd.DataFrame({"chat_id": test["chat_id"], "target_price": [test_predictions[c] for c in test["chat_id"]]})
answer.to_csv(os.path.join(OUT_DIR, "answer.csv"), index=False)
log(f"answer.csv: {len(answer)} строк, из них с ценой {(answer['target_price'] != 'NONE').sum()}")
'''

COMPARE = r'''
# Сверка с answer.csv, который отправлялся на test (0.91)
reference = pd.read_csv(REFERENCE_ANSWER, dtype=str, keep_default_na=False)
merged = reference.merge(answer, on="chat_id", how="outer", suffixes=("_отправленный", "_инференс"))
same = merged["target_price_отправленный"] == merged["target_price_инференс"]
log(f"строк: отправленный {len(reference)}, инференс {len(answer)}; совпадают {int(same.sum())} из {len(merged)} "
    f"({same.mean():.2%})")
differences = merged.loc[~same]
if len(differences) == 0:
    log("answer.csv совпадает с отправленным полностью")
else:
    log("расхождения:\n" + differences.to_string(index=False))
'''


def build():
    cells = [
        md("# Инференс лучшего решения: Qwen3-4B-Base + rsLoRA (без обучения)\n\n"
           "Воспроизводит `answer.csv` лучшего решения (**0.91 на test**) по обученному адаптеру LoRA из "
           "[../llm_qwen](../llm_qwen/llm_qwen.ipynb): та же модель, промпт, батчи генерации и порог NONE. "
           "В конце — сверка с отправленным `answer.csv`. Нужен GPU (мы запускали на Kaggle T4); ~15 минут."),
        md("## Окружение"),
        code(LLM_INSTALL),
        code(LLM_SETUP),
        code(LLM_REQUIREMENTS),
        md("## Адаптер и конфигурация обучения"),
        code(PATHS),
        md("## Данные\n\nОчищенные данные из `preprocessing.ipynb` (`kaggle/data/`). Для ответа нужен только test; "
           "train/val загружаются тем же кодом, что при обучении, чтобы токенизация и промпт совпадали."),
        code(DATA),
        code(METRIC),
        code(BATCHING),
        md("## Промпт и токенизатор (тот же код, что при обучении)"),
        code(LLM_FEATURES),
        md("## Модель: Qwen3-4B-Base + обученный адаптер"),
        code(MODEL),
        md("## Генерация (тот же код, что при обучении)"),
        code(LLM_PREDICT),
        md("## Ответы на test"),
        code(INFER),
        md("## Сверка с отправленным answer.csv"),
        code(COMPARE),
    ]
    nb = nbformat.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    folder = ROOT / "llm_qwen_infer"
    folder.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, folder / "llm_qwen_infer.ipynb")
    print("written", folder / "llm_qwen_infer.ipynb")


if __name__ == "__main__":
    build()
