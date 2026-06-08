# ML-сервис для предсказания одобрения ипотеки

Простой учебный проект для лабораторной работы N10. Сервис помогает сотруднику банка получить прогноз: ипотека будет `approved` или `rejected`.

## Авторы:

- Шанин Иван 505301
- Федоров Вячеслав 504485
- Кураленков Валерий 504796

## Что реализовано

- обработка CSV: пропуски, простая очистка выбросов, кодирование категорий, масштабирование;
- используется реальный датасет `data/loan_data.csv` на 45 000 строк;
- feature engineering: вычисление `loan_percent_income`, если поле не передано;
- сравнение 3 моделей: Logistic Regression, Random Forest, Gradient Boosting;
- выбор лучшей модели по ROC-AUC;
- сохранение модели в `models/model.pkl`;
- FastAPI backend с `/upload-model`, `/predict`, `/predict-from-csv`;
- простой HTML/JS frontend на `/`;
- тесты и SourceCraft CI.

## Установка через uv

```bash
uv sync --extra dev
```

Если `uv` не установлен, сначала поставьте его по документации Astral или временно используйте pip:

```bash
python -m pip install -e ".[dev]"
```

## Обучение модели

Для обучения используется датасет `data/loan_data.csv`.
Целевая колонка — `loan_status`: `1` означает одобрение, `0` означает отказ.

```bash
uv run python -m app.train_model --data data/loan_data.csv --model models/model.pkl
```

После обучения в консоли выводятся ROC-AUC и accuracy для всех моделей.

## Запуск сервиса

```bash
uv run uvicorn app.main:app --reload
```

Открыть интерфейс:

```text
http://127.0.0.1:8000
```

Документация API:

```text
http://127.0.0.1:8000/docs
```

## API

### POST `/upload-model`

Принимает pkl-файл модели через поле `file`.

Ответ:

```json
{
  "status": "success",
  "best_model": "random_forest",
  "metrics": {}
}
```

### POST `/predict`

Принимает одну запись, список записей или объект с ключом `records`.

Пример:

```json
{
  "person_age": 30,
  "person_gender": "male",
  "person_education": "Bachelor",
  "person_income": 80000,
  "person_emp_exp": 6,
  "person_home_ownership": "MORTGAGE",
  "loan_amnt": 12000,
  "loan_intent": "HOMEIMPROVEMENT",
  "loan_int_rate": 10.5,
  "cb_person_cred_hist_length": 7,
  "credit_score": 680,
  "previous_loan_defaults_on_file": "No"
}
```

`loan_percent_income` можно не передавать: сервис вычисляет его как
`loan_amnt / person_income`. Ответ содержит признаки модели, вероятность
одобрения и `loan_status`.

### POST `/predict-from-csv`

Принимает CSV через поле `file`. CSV может быть обычным или уже почти подготовленным. Если в нем есть `loan_status`, сервис дополнительно вернет `roc_auc`.

## Тесты и линтинг

```bash
uv run ruff check app tests scripts
uv run python scripts/check_frontend.py
uv run pytest
uv build
```

## SourceCraft CI

Конфигурация CI лежит в `.sourcecraft/ci.yaml`.

Pipeline выполняет:

- backend lint: `ruff`;
- frontend lint: `scripts/check_frontend.py`;
- tests: `pytest`;
- build: `uv build`.

CI автоматически запускается при push в `main` и при создании pull request в `main`.

## Роли в команде

- ML Engineer: `app/modeling.py`, `app/train_model.py`;
- Backend Developer: `app/main.py`;
- Frontend Developer: `static/index.html`.
