import argparse
import logging
import os
import time
from pathlib import Path

from text_inference.config import Config
from text_inference.data.collect_data import collect_dataset
from text_inference.pipelines.multiprocessing import run_multiprocessing
from text_inference.pipelines.ray_data import run_ray_data
from text_inference.pipelines.ray_remote import run_ray_remote
from text_inference.pipelines.sequential import run_sequential
from text_inference.utils import get_model, write_json_metrics

NUM_NODES = 2
TOTAL_CPUS = 4

logger = logging.getLogger(__name__)


def set_logger(config: Config) -> None:
    log_dir = config.logging.log_dir
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.logging.log_level))

    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = os.path.join(log_dir, f"inference_{time.strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    root_logger.addHandler(file_handler)

    if config.logging.stdout:
        console_handler = logging.StreamHandler()
        console_format = "%(asctime)s - %(levelname)s - %(message)s"

        console_handler.setFormatter(logging.Formatter(console_format))
        root_logger.addHandler(console_handler)

    logger.info(f"Logging to {log_file}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config-path", default="config.yml")
    parser.add_argument("--collect-data", type=bool, default=False)

    args = parser.parse_args()

    config_path = args.config_path
    config = Config.from_yaml(config_path)

    mode = config.process.mode

    set_logger(config)

    result = None

    if args.collect_data:
        total = collect_dataset(config.data.data_dir, config.data.shard_size, config.data.split)
        logger.info(f"Collected {total} texts to {config.data.data_dir}.")

    if mode == "sequential":
        logger.info("Running inference in a sequential mode")
        model = get_model(config.model)
        try:
            result = run_sequential(
                input_dir=config.data.data_dir,
                output_dir=config.result_dir,
                tb_dir=os.path.join(config.logging.tensorboard_dir, mode),
                model=model,
                batch_size=config.process.batch_size,
                model_kwargs=config.model.kwargs,
                start_index=config.process.start_index,
                early_stop=config.process.early_stop,
            )
        except Exception:
            logger.exception("Exception in sequential run")

    elif mode == "multiprocessing":
        logger.info("Running inference in a multiprocessing mode")

        try:
            result = run_multiprocessing(
                input_dir=config.data.data_dir,
                output_dir=config.result_dir,
                tb_dir=os.path.join(config.logging.tensorboard_dir, mode),
                config=config.model,
                num_workers=config.process.num_workers,
                batch_size=config.process.batch_size,
                model_kwargs=config.model.kwargs,
                start_index=config.process.start_index,
                early_stop=config.process.early_stop,
            )
        except Exception:
            logger.exception("Exception in multiprocessing run")

    elif mode == "ray_data":
        logger.info("Running inference in a ray data mode")

        try:
            result = run_ray_data(
                input_dir=config.data.data_dir,
                output_dir=config.result_dir,
                tb_dir=os.path.join(config.logging.tensorboard_dir, mode),
                model_config=config.model,
                model_type=config.model.model_type,
                num_workers=config.process.num_workers,
                batch_size=config.process.batch_size,
                model_kwargs=config.model.kwargs,
                start_index=config.process.start_index,
                early_stop=config.process.early_stop,
            )
        except Exception:
            logger.exception("Exception in ray data run")

    elif mode == "ray_remote":
        logger.info("Running inference in a ray remote mode")

        try:
            result = run_ray_remote(
                input_dir=config.data.data_dir,
                output_dir=config.result_dir,
                tb_dir=os.path.join(config.logging.tensorboard_dir, mode),
                model_config=config.model,
                batch_size=config.process.batch_size,
                max_retries=config.process.max_retries,
                num_workers=config.process.num_workers,
                model_kwargs=config.model.kwargs,
                start_index=config.process.start_index,
                early_stop=config.process.early_stop,
            )

            result["cpus_per_node"] = TOTAL_CPUS // config.process.num_workers
            result["total_cpus"] = NUM_NODES * result["cpus_per_node"]
            result["nodes"] = NUM_NODES

            write_json_metrics(f"{config.output_dir}/metrics", result)
        except Exception:
            logger.exception("Exception in ray remote run")
    else:
        raise ValueError(
            f"Unknown mode {mode}. \
                         Options: sequential, multiprocessing, ray_data, ray_remote."
        )

    if result:
        logger.info("Inference completed successfully.")
        logger.info("Result metrics: %s", result)
    else:
        logger.error("Inference failed. No result metrics available.")


if __name__ == "__main__":
    main()
