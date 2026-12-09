from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from text_inference.config import ModelConfig
from text_inference.model import EmbeddingModel, TextModel


def register_time(func, tb_logger, name, step, *args, **kwargs):
    start = time.perf_counter()
    result = func(*args, **kwargs)
    tb_logger.log(name, time.perf_counter() - start, step)
    return result


def get_model(config: ModelConfig):
    if config.model_type == "embeddings":
        return EmbeddingModel(config)
    elif config.model_type == "text":
        return TextModel(config)

    raise ValueError(f"Unknown model_type {config.model_type}. Options: embeddings, text.")


lock = threading.Lock()


def register_time_mt(func, *args, **kwargs):
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start


def log_mt(logger, result):
    lock.acquire()
    logger.info(result)
    lock.release()


def write_json_metrics(output_dir: str | Path, result: dict):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(output_dir, f"inference_{time.strftime('%Y%m%d_%H%M%S')}.json")

    with open(path, "w", encoding="utf-8") as file:
        json.dump(result, file)
