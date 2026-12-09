from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch.utils.data as data
from datasets import load_dataset

from text_inference.config import Config


def prepare_dataset(
    dataset_name: str,
    source_name: str,
    output_dir: Path,
    split: str | None = None,
    shard_size: int = 5000,
) -> int:

    dataset = load_dataset(dataset_name, split=split, streaming=True, token=False)

    output_dir.mkdir(parents=True, exist_ok=True)

    buffer = []
    shard_index = 0
    total = 0

    if split is None:
        dataset = data.ChainDataset(dataset.values())

    def flush(rows):
        nonlocal shard_index
        if not rows:
            return
        table = pa.Table.from_pylist(rows)
        path = output_dir / f"{source_name}_{shard_index:05d}.parquet"
        pq.write_table(table, path)
        shard_index += 1

    for index, row in enumerate(dataset):
        record = {
            "id": f"{source_name}:{index}",
            "source": source_name,
            "text": row["text"].strip(),
        }

        if "label" in row:
            record["source_label"] = row["label"]

        buffer.append(record)
        total += 1
        if len(buffer) >= shard_size:
            flush(buffer)
            buffer = []

    flush(buffer)
    return total


def collect_dataset(
    output_dir: str | Path = "data/shards",
    shard_size: int = 5000,
    split: str | None = None,
    logs: bool = True,
) -> int:

    logger = logging.getLogger(__name__)

    output_dir = Path(output_dir)
    sources = [
        ("IlyaGusev/gazeta", "gazeta"),
        ("wangrongsheng/ag_news", "ag_news"),
        ("mteb/amazon_polarity", "amazon_polarity"),
    ]

    if logs:
        logger.info(
            f"Collecting dataset from 3 sources: {', '.join([item[1] for item in sources])}"
        )

    total = 0
    for dataset_name, source_name in sources:
        try:
            count = prepare_dataset(
                dataset_name, source_name, output_dir, split=split, shard_size=shard_size
            )
            if logs:
                logger.info(
                    f"Collected {count} items from source {source_name}. \
                    Split into {math.ceil(count / shard_size)} shards."
                )

        except Exception as ex:
            if logs:
                logger.exception(ex)
        total += count

    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", default="config.yml")
    parser.add_argument("--logs", default=False)
    args = parser.parse_args()

    config = Config.from_yaml(args.config_path)
    collect_dataset(config.data.data_dir, config.data.shard_size, config.data.split, logs=args.logs)


if __name__ == "__main__":
    main()
