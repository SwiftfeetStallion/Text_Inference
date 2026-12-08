# Распределённый пакетный inference на Ray


## Установка

```bash
git clone https://github.com/SwiftfeetStallion/Text_Inference.git

cd RayProject
python -m venv env
env/Scripts/Activate.ps1 (Windows)
source env/bin/activate (Linux)

docker-compose up -d
pip install -e ".[dev]"
```


## Сбор данных

Папка с данными `data` уже есть в репозитории. Но можно всё равно запустить их сборку, изменив, например, директорию или размер shard.

```bash
python src/text_inference/data/collect_data.py
```

## Запуск тестов

```bash
pytest -q
```

## Запуск inference

```bash
python scripts/run_inference.py
```

Все параметры запуска предварительно настраиваются в файле **config.yml**.