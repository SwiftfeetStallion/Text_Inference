from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq


def get_shards(input_dir: str | Path) -> list[Path]:
    if not Path(input_dir).exists():
        raise Exception(f"Input path {input_dir} doesn't exist")
    return sorted(Path(input_dir).glob("*.parquet"))


def read_parquet(path: str | Path) -> list[dict]:
    path = Path(path)

    if not path.exists():
        raise ValueError(f"Path {path} doesn't exist")

    table: list[dict] = pq.read_table(path).to_pylist()
    return table


def write_parquet(records: Iterable[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(records)

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, output_path)
