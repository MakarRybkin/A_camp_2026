# Avito DS Bootcamp 2026 Winter: максимальная цена покупателя

Задача : по диалогу покупателя и продавца найти максимальную цену, которую назвал сам покупатель, — дословный фрагмент текста или `NONE`. Метрика — макро-F1 по 4 вертикалям с точным совпадением строки.

**Лучшее решение — дообучение LLM: Qwen3-4B-Base + rsLoRA, модель генерирует ответ.** 0.91 на test, 0.9009 на val.
Ноутбук обучения: [kaggle/llm_qwen/llm_qwen.ipynb](kaggle/llm_qwen/llm_qwen.ipynb).

## Как получить answer.csv

**Готовый файл** лучшего решения: [kaggle/llm_qwen/output/answer.csv](kaggle/llm_qwen/output/answer.csv).

**Что лежит в Git LFS** (перед клонированием: `git lfs install`):
- адаптер LoRA лучшего решения с токенизатором и `inference_config.json`, где записаны конфигурация и порог NONE: [kaggle/llm_qwen/output/model/](kaggle/llm_qwen/output/model/);
- очищенные данные после `preprocessing.ipynb`: [kaggle/data/](kaggle/data/) (`train_clean.csv`, `val_clean.csv`, `test.csv`).

Веса остальных моделей (энкодеры, 0,6–1,1 ГБ) и исходные данные соревнования в репозиторий не выложены. Исходные CSV нужно положить в папку `Данные_для_кандидатов/`.

### Вариант 1: воспроизвести скор инференсом, без обучения (~15 минут на GPU)

Ноутбук [kaggle/llm_qwen_infer/llm_qwen_infer.ipynb](kaggle/llm_qwen_infer/llm_qwen_infer.ipynb) загружает Qwen3-4B-Base и обученный адаптер из LFS. Затем он генерирует ответы на test тем же кодом промпта и генерации, что при обучении, с тем же порогом, и **сверяет результат с отправленным `answer.csv`**.

```bash
git lfs install
git clone https://github.com/MakarRybkin/A_camp_2026.git
cd A_camp_2026
pip install -r kaggle/llm_qwen_infer/requirements.txt
cd kaggle/llm_qwen_infer
jupyter nbconvert --to notebook --execute llm_qwen_infer.ipynb
```

- Нужен GPU с ~10 GB памяти и интернет: базовая модель скачивается с Hugging Face.
- Ответ сохраняется в `kaggle/llm_qwen_infer/local_out/answer.csv`, на Kaggle — в `/kaggle/working/answer.csv`.
- **Проверка:** прогон на Kaggle T4 дал `answer.csv`, который **побайтово совпадает с отправленным** (3349 из 3349 строк). Лог: [kaggle/llm_qwen_infer/output/train_log.txt](kaggle/llm_qwen_infer/output/train_log.txt).

### Вариант 2: воспроизвести с нуля, с обучением

1. Предобработка (CPU, локально):
   ```bash
   pip install -r requirements.txt
   jupyter nbconvert --to notebook --execute --inplace preprocessing.ipynb
   ```
   Ноутбук сохраняет очищенные `train_clean.csv`, `val_clean.csv` и `test.csv` в [kaggle/data/](kaggle/data/). Они уже лежат в репозитории.
2. Обучение и предсказание (GPU). Я запускал на Kaggle, на 2× Tesla T4 16 GB:
   - загрузить три файла из `kaggle/data/` как датасет Kaggle и подключить его к ноутбуку [kaggle/llm_qwen/llm_qwen.ipynb](kaggle/llm_qwen/llm_qwen.ipynb);
   - включить GPU T4 x2 и интернет: модель скачивается с Hugging Face;
   - зависимости среды, в которой шло обучение: [kaggle/llm_qwen/requirements.txt](kaggle/llm_qwen/requirements.txt);
   - **Run All** → в `/kaggle/working/` появятся `answer.csv`, адаптер, лог и метрики. Весь ноутбук идёт ~1,5 часа.

   Вне Kaggle (когда нет `/kaggle/input`) обучающие ноутбуки сами переключаются в проверочный режим SMOKE на маленькой случайной модели. Для настоящего обучения в ячейке «Конфигурация» уберите блок `if not ON_KAGGLE: CFG.update(...)`.

Остальные модели запускаются так же: у каждого ноутбука в `kaggle/<имя>/` есть свой `requirements.txt` и папка `output/` с результатами.

## 1. EDA

- **Полный EDA:** [eda_full.ipynb](eda_full.ipynb). 13 разделов: вертикали, утечки, длина диалогов, спецтокены, где лежит target, «максимум или последнее», цены словами, формат, контекст, слова-маркеры, числа в NONE-диалогах, гипотеза про исход сделки. В конце итоги.
- **Короткая версия и главные выводы:** начало [preprocessing.ipynb](preprocessing.ipynb).

Главное, что определило решение:
- **Задача извлекающая:** в 99,6% случаев target дословно стоит в репликах покупателя. Регистр, приписки («тыс», «₽», «к») и точки нужно сохранять как в тексте.
- **Решает контекст, а не само число.** В NONE-диалогах числа — это даты, размеры, годы, чужие цены. Цену выдают «за», «отдадите», «готов», «бюджет».
- **«Максимум» нельзя брать по всем числам покупателя:** так совпадает с target лишь в 56–71% случаев. Цены записаны в разных масштабах («5» может значить 5 млн).
- **Services — самая трудная вертикаль:** цена есть только в 8–13% диалогов.
- **Эмодзи записаны кодами** `\uD83D…`, личные данные заменены метками. В них есть цифры, но это не числа.

## 2. Предобработка

[preprocessing.ipynb](preprocessing.ipynb) — общая для всех моделей. Из train и val убираются строки с ошибками разметки:
- одинаковые диалоги с разной разметкой;
- target, которого нет в тексте (скрыт анонимизацией или с мусорным символом);
- target, который есть только у продавца;
- target, нарушающий правила оформления ответа;
- утечка: диалоги val, которые дословно есть в train.

Всего убрано 30 строк из train и 9 из val. **Тексты не меняются:** метки и эмодзи-коды остаются, потому что в test они тоже есть.

## 3. Подходы и выбор моделей

Регулярные выражения я отбросил после EDA: решает контекст, а не форма числа. Проверил три постановки задачи:

1. **BIO-разметка токенов** (как NER). Энкодер помечает токены цены у покупателя, ответ — лучший спан. Исправил декодирование, чтобы спан не обрывался посреди слова: правило подобрано на dev, +0.007 к val.
2. **Извлекающий QA** (как SQuAD 2.0). Вопрос «какую максимальную цену покупатель готов заплатить?» плюс окно диалога. Модель выдаёт начало и конец ответа или «ответа нет».
3. **Генерация ответа LLM** (Qwen3-4B-Base + rsLoRA). Модель читает диалог и пишет цитату цены или `NONE`. Loss считается только по ответу. Вариант с рассуждением перед ответом (CoT) сделан по идее статьи *A Reasoning Paradigm for Named Entity Recognition* (ReasoningNER, AAAI-26): рассуждение «числа покупателя → цитата с его ценой → ответ» строится автоматически из разметки.

**Как выбирал модели.** Сайт Russian SuperGLUE во время работы не открывался, поэтому я опирался на статьи из Google Scholar и arXiv, а также на подсказки Claude:
- [A Family of Pretrained Transformer Language Models for Russian](https://arxiv.org/abs/2309.10931): ruRoBERTa-large — сильнейший чистый энкодер для русского;
- статья mmBERT ([arXiv 2509.06888](https://arxiv.org/abs/2509.06888)): современный многоязычный энкодер с контекстом 8k;
- ReasoningNER (AAAI-26): CoT для NER на основе Qwen3.

Дополнительно для каждого токенизатора проверял, какую долю target можно точно восстановить из токенов: XLM-R 98,8%, ruRoBERTa и mmBERT 99,97%. Для XLM-R добавил очистку ответа (дефис, диапазон), что подняло этот потолок до 99,6%.

**Почему LLM.** На val и test она лучше энкодеров, особенно в Services (0.805 против ~0.76). При этом прошла только 44% эпохи за 70 минут. Qwen3.5-4B пробовал, но на T4 она слишком медленная: 24 слоя линейного внимания идут без быстрых ядер. Перешёл на Qwen3-4B, основу ReasoningNER.

**Обучение на train + val.** Без отложенной выборки (фиксированные эпохи и порог из прогона с dev) модели **проиграли** на test около 0.01: не было ни выбора чекпойнта, ни своего порога. Вариант «train + val, но dev 10% для ранней остановки и порога» дал на test 0.8845 против 0.88 у исходной модели, то есть на уровне исходной модели, и не проиграл.

**Ансамбль BIO + QA** на ruRoBERTa не помог: модели совпадают в 97% ответов, а голосование, подобранное на dev, ухудшило val.

## 4. Результаты

- **Dev:** 10% train, на них ранняя остановка и порог `NONE`.
- **Val:** отложенная выборка, ни для каких решений не использовалась.
- **Test:** результат отправки на Stepik.

| подход | модель | dev | val | test |
|---|---|---|---|---|
| BIO | mmBERT-base | 0.8656 | 0.8593 | 0.8677 |
| BIO + исправленное декодирование | mmBERT-base (те же веса) | 0.8688 | 0.8666 | — |
| BIO | ruRoBERTa-large | 0.8854 | 0.8881 | — |
| BIO, train + val без dev | ruRoBERTa-large | — | — | 0.87 |
| QA | XLM-RoBERTa-large | 0.8993 | 0.8888 | 0.88 |
| QA | ruRoBERTa-large | 0.8919 | 0.8849 | 0.88 |
| QA, train + val без dev | ruRoBERTa-large | — | — | 0.87 |
| QA, train + val с dev 10% | XLM-RoBERTa-large | 0.9133* | — | 0.8845 |
| **LLM, генерация ответа** | **Qwen3-4B-Base + rsLoRA** | **0.8997** | **0.9009** | **0.91** |
| LLM + CoT (ReasoningNER) | Qwen3-4B-Base + rsLoRA | 0.8778 | | |

\* другое разбиение dev (10% от train + val), порог подобран на нём же — с остальными dev напрямую не сравнивается.

## Структура

| путь | что внутри |
|---|---|
| [preprocessing.ipynb](preprocessing.ipynb) | короткий EDA, выводы, общая предобработка → `kaggle/data/` |
| [eda_full.ipynb](eda_full.ipynb) | полный EDA |
| [requirements.txt](requirements.txt) | зависимости для `preprocessing` и `eda_full` |
| [kaggle/llm_qwen_infer/](kaggle/llm_qwen_infer/) | инференс лучшего решения без обучения и сверка с отправленным `answer.csv` |
| `kaggle/<модель>/` | ноутбук обучения, `requirements.txt` среды обучения, `output/` с `answer.csv`, метриками, логом и графиком loss |
| [kaggle/build_notebooks.py](kaggle/build_notebooks.py), [build_llm_notebook.py](kaggle/build_llm_notebook.py), [build_llm_cot_notebook.py](kaggle/build_llm_cot_notebook.py), [build_llm_infer_notebook.py](kaggle/build_llm_infer_notebook.py) | генераторы ноутбуков: общий код (данные, метрика, цикл обучения, отчёт) лежит в одном месте |

Все прогоны обучения шли на Kaggle, на 2× Tesla T4 16 GB, с подробным логом каждого шага (`train_log.txt`) и итоговой F1 на val.
