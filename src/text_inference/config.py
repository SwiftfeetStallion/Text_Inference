from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import dacite
import yaml


@dataclass
class ModelConfig:
    model_type: str = "embeddings"
    model_name: str = "multilingual-e5-small"
    base_url: str = "http://localhost:8002/v1"
    api_key: str = "not-needed"
    max_retries: int = 3
    timeout: int = 300
    kwargs: dict = field(default_factory=dict)


@dataclass
class DataConfig:
    data_dir: str = "data/shards"
    shard_size: int = 5000
    split: Optional[str] = None


@dataclass
class ProcessConfig:
    mode: str = "multiprocessing"
    result_dir: str = "results/multiprocessing"
    batch_size: int = 32
    num_workers: int = 1
    max_retries: int = 4
    device: str = "cpu"
    early_stop: Optional[int] = None
    start_index: int = 0


@dataclass
class LogConfig:
    stdout: bool = True
    log_level: str = "INFO"
    log_dir: Optional[str] = None
    tensorboard_dir: Optional[str] = None


@dataclass
class Config:
    output_dir: str = "output"
    result_dir: Optional[str] = None

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    logging: LogConfig = field(default_factory=LogConfig)
    process: ProcessConfig = field(default_factory=ProcessConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        config_path = Path(path).resolve()

        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)

        return cls.from_dictionary(config_dict)

    @classmethod
    def from_dictionary(cls, config_dict: dict) -> Config:
        config: Config = dacite.from_dict(data_class=cls, data=config_dict)
        if not config.logging.log_dir:
            config.logging.log_dir = f"{config.output_dir}/logs"

        if not config.logging.tensorboard_dir:
            config.logging.tensorboard_dir = f"{config.output_dir}/tensorboard"

        config.result_dir = f"{config.output_dir}/{config.process.result_dir}"

        return config
