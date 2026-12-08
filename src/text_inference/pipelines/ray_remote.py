from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import psutil
import ray

from text_inference.metrics import MetricsLogger
from text_inference.processing import process_batch
from text_inference.storage import get_shards, read_parquet, write_parquet
from text_inference.utils import get_model, log_mt, register_time_mt

#log_config = ray.LoggingConfig(
#    encoding="JSON",
#    log_level=logging.DEBUG
#)

logger = logging.getLogger(__name__)

@ray.remote
def process_shard(input_path: str, output_path: str,
                  model_config, batch_size: int=64, model_kwargs: dict={}) -> dict | None:
    input_path = str(input_path).replace("\\", "/")
    output_path = str(output_path).replace("\\", "/")
    
    if Path(output_path).exists():
        return None

    model = get_model(model_config)

    process = psutil.Process(os.getpid())

    worker_id = ray.get_runtime_context().get_actor_id()
    log_mt(logger, f"Worker {worker_id}. Processing shard {Path(input_path).name}")


    dataset_name = [item for item in ["gazeta", "ag_news", "amazon_polarity"] 
                    if Path(input_path).name.startswith(item)][0]

    records, read_time = register_time_mt(read_parquet, input_path)
    log_mt(logger, f"Worker {worker_id}. Read {len(records)} records from the shard path")

    output = []
    started = time.perf_counter()
    for start in range(0, len(records), batch_size):
        output.extend(
            process_batch(
                records[start : start + batch_size],
                model, dataset_name=dataset_name, **model_kwargs))

    _, write_time = register_time_mt(write_parquet, output, output_path)
    log_mt(logger, f"Worker {worker_id}. Shard was proccessed and saved. Result: {output}")

    return {
        "total": len(output),
        "read_time": read_time,
        "write_time": write_time,
        "total_time": time.perf_counter() - started,
        "memory": process.memory_info().rss / (1024 ** 2)
    }


def run_ray_remote(
    input_dir: str | Path,
    output_dir: str | Path,
    tb_dir: str | Path,
    model_config,
    batch_size: int=64,
    max_retries: int=4,
    num_workers: int=4,
    model_kwargs: dict={},
    start_index: int=0,
    early_stop: int=None) -> dict:

    tb_logger = MetricsLogger(tb_dir)

    #ray.init(f"ray://localhost:{os.getenv('RAY_CLIENT_PORT')}", logging_config=log_config)
    ray.init(f"ray://localhost:{os.getenv('RAY_CLIENT_PORT')}")

    total_records = 0

    started = time.perf_counter()
    shards = get_shards(input_dir)
    paths = [
        (str(shard_path), str(Path(output_dir) / Path(shard_path).name))
        for shard_path in shards[start_index:]
    ]

    if early_stop:
        paths = paths[:early_stop]
        logger.info(
            f"Will process only {early_stop} shards according to the early stopping condition")


    futures = [
        process_shard.options(max_retries=max_retries, num_cpus=num_workers).remote(
            input_path, output_path,
            model_config, batch_size, model_kwargs)
        for input_path, output_path in paths
    ]

    for step, result in enumerate(ray.util.as_completed(futures)):
        if not result:
            continue
        tb_logger.log("performance/shard_reading_time", result["read_time"], step)
        tb_logger.log("performance/shard_writing_time", result["write_time"], step)
        tb_logger.log_throughput(result["total"], result["total_time"], step)
        tb_logger.log("memory/stack_size_mb", result["memory"], step)
        total_records += result["total"]


    elapsed = time.perf_counter() - started
    tb_logger.log("performance/execution_time", elapsed)
    tb_logger.log("performance/throughput", total_records / elapsed if elapsed else 0.0)
    tb_logger.close()

    return {
        "backend": "ray_remote",
        "records_processed": total_records,
        "elapsed_seconds": elapsed,
        "throughput_records_per_second": total_records / elapsed if elapsed else 0.0
    }
