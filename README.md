# Агент-помощник QA-инженера

Зачетная работа по курсу «Генеративные и языковые модели». Агент на LangChain и GigaChat сам выбирает tool по запросу:

- `check_endpoint` делает GET-запрос и показывает статус, время ответа и тело;
- `validate_json` проверяет JSON по JSON Schema;
- `web_search` ищет причины ошибок в интернете.

Выбранный tool, аргументы и результат печатаются в консоль. История диалога хранится в SQLite, трейсы уходят в Langfuse. `session_id` в Langfuse совпадает с `thread_id` диалога.

Модель подключена через `langchain-gigachat`, как в уроках 3 и 6. Mistral из урока 6 не используется, потому что на бесплатном тарифе доступа к API больше нет.

## Запуск

Нужен Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

В Linux и macOS окружение активируется командой `source .venv/bin/activate`.

Скопируйте `.env.example` в `.env` и впишите ключи GigaChat и Langfuse. В `MODEL` укажите модель с вызовом функций, демонстрация записана на `GigaChat-3-Ultra`.

Проверка сертификатов GigaChat по умолчанию отключена, как на практике. Чтобы ее включить, поставьте `GIGACHAT_VERIFY_SSL_CERTS=True` и укажите в `GIGACHAT_CA_BUNDLE_FILE` путь к корневому сертификату НУЦ Минцифры.

```
python chat.py
python experiment.py
pytest
```

Чтобы продолжить старый диалог, передайте его идентификатор: `python chat.py chat-1a2b3c4d`.

Для `demo.ipynb` локально нужен Jupyter (`pip install notebook`). В Colab код скачивается из репозитория, ключи берутся из секретов Colab: `GIGACHAT_CREDENTIALS`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`.

## Демонстрация

В `demo.ipynb` один диалог из пяти запросов: проверка адреса, валидация полученного ответа из памяти, проверка с поиском причины ошибки, вопрос без tools и отказ на localhost.

`experiment.py` создает в Langfuse датасет с запросами и ожидаемыми tools, прогоняет по нему агента и сравнивает вызванные tools с ожидаемыми.
