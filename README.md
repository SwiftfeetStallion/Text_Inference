# Распределённый пакетный inference на Ray


## Установка

Python 3.10 or 3.11 is recommended.

```bash
cd RayProject
python -m venv env
env\Scripts\Activate.ps1

docker-compose up -d
pip install -e .
```


## Сбор данных

```bash
python src/text_inference/data/collect_data.py
```



## 3. Запуск тестов

```bash
pytest -q
```


## 4. Запуск inference

```bash
python scripts/run_inference.py
```

Все параметры запуска настраиваются в файле **config.yml**.