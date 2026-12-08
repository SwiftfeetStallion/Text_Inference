from __future__ import annotations

import threading
import time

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
    logger.debug(result)
    lock.release()