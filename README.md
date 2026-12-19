# Распределённый пакетный inference на Ray

## Основная структура проекта

```text
├── README.md
├── data
│   └── shards
├── scripts
│   ├── run_inference.py
│   └── run_streamlit.py
├── src
│   └── text_inference
│       ├── data
│       └── pipelines
├── tests
├── .env
├── config.yml
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```


## Архитектура

<img src="imgs/architecture.png">

Особенности:
- Четыре способа запуска inference:
  -  Sequential (последовательная обработка shards)
  -  Multiprocessing (использование ThreadPoolExecutor) 
  -  Ray data (локальный кластер из одного узла) 
  -  Ray remote (кластер с тремя узлами) 

- Возможность запуска с двумя моделями:
  - Qwen - текстовая модель, запущенная на сервере через `llama.cpp` в своём контейнере

  - E5 - модель embedding'ов, запущенная в отдельном контейнере с помощью `huggingface/text-embeddings-inference`

- Изменение настроек в файле `config.yml`
- Отслеживание состояния кластера ray через ray dashboard
- Тесты в папке `tests`
- Логирование метрик в tensorboard, streamlit с результатами масштабирования


## Установка (Windows)

```bash
git clone https://github.com/SwiftfeetStallion/Text_Inference.git

cd Text_Inference
python3.11 -m venv env
env/Scripts/Activate.ps1

docker-compose up -d
pip install -e ".[dev]"

$env:RAY_AUTH_MODE="disabled"  # отключение аутентификации для ray remote
```

Отдельно docker-образы для кластера ray и модели можно скачать так:

```bash
docker pull nameofmyuser/ray:2.61.0
docker pull nameofmyuser/emb-model:latest


docker run -d --name emb-model --env-file .env -p 8002:8080 -v e5-data:/data --restart unless-stopped nameofmyuser/emb-model
```


## Сбор данных

Папка с данными `data` уже есть в git lfs. Но можно всё равно запустить их сборку, изменив, например, директорию или размер shard.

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

**Параметры командной строки**:
- `--config-path` - путь к файлу с настройками. По умолчанию равен **config.yml**
- `--collect-data` - отвечает за запуск сборки данных. По умолчанию - **False**


## Эксперимент с отказоустойчивостью

- Запустить `python scripts/run_inference.py` с настройками **ray remote**.
- Отключить узел: `docker compose kill ray-worker-2`.
- Проверить в ray dashboard, что праграмма продолжает выполняться.
- Восстановить узел: `docker compose up -d ray-worker-2`.

## Просмотр метрик в tensorboard

```bash
tensorboard --logdir [path]
```

## Графики ускорения в streamlit

```bash
streamlit run scripts/run_streamlit.py
```

**Параметры командной строки**:
- `--input-dir` - путь к директории с собранными метриками в формате json. По умолчанию равен **output/metrics**
- `--output-dir` - путь к папке для сохранения итогового результата в формате csv. По умолчанию - **streamlit/metrics**
- `--csv_path` - путь к файлу csv, содержащему таблицу метрик. Если предоставлен, программа возьмёт результаты оттуда, игнорируя предыдущие 2 параметра. По умолчанию - **None**

## Результаты

### Графики метрик

Ниже показаны графики основных метрик при запуске каждого из 4-х способов inference на 100 000 текстах.

#### Sequential mode

<img src="imgs/seq_time.jpg">
<img src="imgs/seq_mem.jpg">

#### Multiprocessing mode

<img src="imgs/mul_time.jpg">
<img src="imgs/mul_mem.jpg">

#### Ray data mode

<img src="imgs/data_time.jpg">
<img src="imgs/data_mem.jpg">

#### Ray remote mode

<img src="imgs/rem_time.jpg">
<img src="imgs/rem_mem.jpg">

В случае с ray-remote и sequential пропускная способность возрастает после обработки первых нескольких shard'ов, тогда как время исполнения, чтения и записи падает.

### Масштабирование

Ниже показаны графики запуска ray remote на кластере с двумя узлами и разным количеством используемых CPU.

#### Ускорение в зависимости от числа ядер

<img src="imgs/speedup.png">

#### Время исполнения при разном количестве CPU

<img src="imgs/execution_time.png">

#### Иллюстрация закона Амдала

<img src="imgs/amdal_low.png">

#### Сравнительная таблица

<img src="imgs/table.png">

## Пример повторного выполнения задачи в случае провала

<img src="imgs/cluster_job.png">

Здесь изначально было 20 задач, но 3 не смогли завершиться успешно, поэтому были назначены ещё 3. Всего стало 23.

## Сравнение подходов при запуске на различном количестве текстов

| Метод  | Время (сек.) |  Число текстов (тыс.) | Число текстов в секунду|
|-------|-----|-------|---------|
| Sequential | 525  | 25 | **48** |
| Multiprocessing   | 554 | 25   | 45 |
| Ray data   | 2984  | 25   | 8 |
| Ray remote (4 tasks/node)  | 567  | 25  | 44 |
| Ray remote (1 tasks/node)  | 1843  | 25  | 13 |
||||
| Sequential | 2476  | 100 | 40 |
| Multiprocessing   | 2201 | 100   | **45** |
| Ray data   | 10046  | 100   | 10 |
| Ray remote (1 tasks/node)  | 2360  | 100  | 40 |

## Ограничения

На копмьютере с 16ГБ RAM запуск ray remote с 1 CPU на задачу может вызывать ошибку OOM. Чтобы избежать подобной ситуации, можно увеличить параметр `num_workers` в **config.yml**, а также отключить один из узлов кластера: `docker compose kill ray-worker-2`.  