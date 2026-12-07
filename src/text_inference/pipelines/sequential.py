from __future__ import annotations

from pathlib import Path
import time

from text_inference.processing import process_batch
from text_inference.storage import read_parquet, write_parquet, get_shards
from text_inference.metrics import MetricsLogger
from text_inference.utils import register_time

import logging


def run_sequential(
    input_dir: str | Path,
    output_dir: str | Path,
    tb_dir: str | Path,
    model,
    batch_size: int = 64,
    model_kwargs: dict=None,
    early_stop: int=None) -> dict:

    logger = logging.getLogger(__name__)
    tb_logger = MetricsLogger(tb_dir)

    started = time.perf_counter()
    total_records = 0
    step = 0

    for shard_idx, shard_path in enumerate(get_shards(input_dir)):
        output_path = Path(output_dir) / Path(shard_path).name

        if output_path.exists():
            continue

        logger.debug(f"Processing shard {Path(shard_path).name}")

        dataset_name = [item for item in ["gazeta", "ag_news", "amazon_polarity"] 
                        if Path(shard_path).name.startswith(item)][0]

        
        #records = read_parquet(shard_path)
        records = register_time(
            read_parquet, tb_logger,
            "performance/shard_reading_time", step,
            shard_path)

        logger.debug(f"Read {len(records)} records from the shard path")

        processed = []
        start_shard = time.perf_counter()
        for start in range(0, len(records), batch_size):
            processed.extend(
                process_batch(
                    records[start : start + batch_size],
                    model, dataset_name=dataset_name, **model_kwargs))

        tb_logger.log_throughput(len(processed), time.perf_counter() - start_shard, step)
        tb_logger.log_memory(step)
        #write_parquet(processed, output_path)

        register_time(
            write_parquet, tb_logger,
            "performance/shard_writing_time", step,
            processed, output_path)

        logger.debug(f"Shard was proccessed and saved. Result: {processed}")

        total_records += len(processed)
        step += (len(processed) // batch_size + 1)

        if early_stop and shard_idx + 1 >= early_stop:
            logger.info(f"{early_stop} shards were processed. Early stopping condition is achieved. Stopping execution")
            break

    elapsed = time.perf_counter() - started
    tb_logger.log("performance/execution_time", elapsed)
    tb_logger.log("performance/throughput", total_records / elapsed if elapsed else 0.0)
    tb_logger.close()

    return {
        "backend": "sequential",
        "records_processed": total_records,
        "elapsed_seconds": elapsed,
        "throughput_records_per_second": total_records / elapsed if elapsed else 0.0
    }
