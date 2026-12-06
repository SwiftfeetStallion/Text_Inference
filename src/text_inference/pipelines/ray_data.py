from __future__ import annotations

from pathlib import Path
import time
import ray

from text_inference.processing import BatchProcessor
from text_inference.storage import get_shards
from text_inference.metrics import MetricsLogger
from text_inference.utils import register_time

import logging

def run_ray_data(
    input_dir: str | Path,
    output_dir: str | Path,
    tb_dir: str | Path,
    model_config,
    model: str="embeddings",
    batch_size: int=64,
    num_workers: int=4,
    max_retries: int=4,
    model_kwargs: dict=None) -> dict:

    logger = logging.getLogger(__name__)
    tb_logger = MetricsLogger(tb_dir)

    started = time.perf_counter()
    total_records = 0
    step = 0
    
    for shard_path in get_shards(input_dir):
        output_path = Path(output_dir) / Path(shard_path).name

        if output_path.exists():
            continue

        logger.debug(f"Processing shard {Path(shard_path).name}")

        dataset_name = [item for item in ["gazeta", "ag_news", "amazon_polarity"] 
                        if Path(shard_path).name.startswith(item)][0]

        #ds = ray.data.read_parquet(shard_path)
        ds = register_time(
            ray.data.read_parquet, tb_logger,
            "performance/shard_reading_time", step,
            shard_path)

        logger.debug(f"Read {ds.count()} records from the shard path")

        start_shard = time.perf_counter()

        processed = ds.map_batches(
            BatchProcessor,
            compute=ray.data.ActorPoolStrategy(size=num_workers),
            batch_size=batch_size,
            fn_args=[dataset_name],
            fn_kwargs=model_kwargs,
            fn_constructor_args=[model_config, model]
        )

        tb_logger.log_throughput(processed.count(), time.perf_counter() - start_shard, step)
        tb_logger.log_memory(step)


        #processed.write_parquet(output_path)
        register_time(
            processed.write_parquet, 
            "performance/shard_writing_time", step,
            output_path)

        logger.debug(f"Shard was proccessed and saved. Result: {processed}")

        total_records += processed.count()
        step += (processed.count() // batch_size + 1)

        if processed.count() >= 10000:
            break
    
        elapsed = time.perf_counter() - started
        tb_logger.log("performance/execution_time", elapsed)
        tb_logger.log("performance/throughput", total_records / elapsed if elapsed else 0.0)

        tb_logger.close()
    
        return {
            "backend": "ray_data",
            "records_processed": total_records,
            "elapsed_seconds": elapsed,
            "throughput_records_per_second": total_records / elapsed if elapsed else 0.0
        }