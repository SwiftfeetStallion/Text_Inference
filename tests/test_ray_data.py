from unittest.mock import Mock

import pytest

from text_inference.pipelines import ray_data as pipeline


class FakeDataset:

    def __init__(self, records, name="dataset"):
        self.records = records
        self.name = name
        self.repartition_calls = []
        self.map_batches_calls = []
        self.write_calls = []

    def repartition(self, num_blocks):
        self.repartition_calls.append(num_blocks)
        return self

    def count(self):
        return len(self.records)

    def map_batches(self, batch_cls, **kwargs):
        self.map_batches_calls.append((batch_cls, kwargs))
        return FakeDataset(self.records, name=f"{self.name}-processed")

    def write_parquet(self, output_path):
        self.write_calls.append(output_path)


def configure_register_time(monkeypatch):
    calls = []

    def register_time(func, logger, metric_name, step, *args):
        calls.append((func, logger, metric_name, step, args))
        return func(*args)

    monkeypatch.setattr(pipeline, "register_time", register_time)
    return calls


def test_shard_processing(
    monkeypatch, tmp_path
):
    shard = tmp_path / "gazeta_000.parquet"
    dataset = FakeDataset([{"id": 1}, {"id": 2}, {"id": 3}])
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [shard])
    monkeypatch.setattr(pipeline.ray.data, "read_parquet", Mock(return_value=dataset))
    register_calls = configure_register_time(monkeypatch)

    metrics = Mock()
    monkeypatch.setattr(pipeline, "MetricsLogger", Mock(return_value=metrics))

    result = pipeline.run_ray_data(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        model_config={"model": "test"},
        model_type="embeddings",
        batch_size=2,
        num_workers=3,
        model_kwargs={"normalize": True},
    )

    assert result["backend"] == "ray_data"
    assert result["records_processed"] == 3
    assert result["elapsed_seconds"] >= 0
    assert result["throughput_records_per_second"] >= 0

    assert dataset.repartition_calls == [3]
    assert len(dataset.map_batches_calls) == 1
    batch_cls, kwargs = dataset.map_batches_calls[0]
    assert batch_cls is pipeline.BatchProcessor

    assert [item[2] for item in register_calls] == [
        "performance/shard_reading_time",
        "performance/shard_writing_time",
    ]
    assert register_calls[0][4] == (shard,)
    assert register_calls[1][4] == (tmp_path / "output",)
    metrics.log_throughput.assert_called_once()
    metrics.log_memory.assert_called_once_with(0)
    metrics.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("filename", "expected_name"),
    [
        ("gazeta_train.parquet", "gazeta"),
        ("ag_news_train.parquet", "ag_news"),
        ("amazon_polarity_train.parquet", "amazon_polarity"),
    ],
)
def test_dataset_detection(
    monkeypatch, tmp_path, filename, expected_name
):
    shard = tmp_path / filename
    dataset = FakeDataset([1])
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [shard])
    monkeypatch.setattr(pipeline.ray.data, "read_parquet", lambda path: dataset)
    configure_register_time(monkeypatch)
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: Mock())

    pipeline.run_ray_data(
        tmp_path / "input", tmp_path / "output", tmp_path / "tb", {},
        model_kwargs={},
    )

    assert dataset.map_batches_calls[0][1]["fn_args"] == [expected_name]


def test_early_stopping(
    monkeypatch, tmp_path
):
    shards = [
        tmp_path / "gazeta_0.parquet",
        tmp_path / "ag_news_1.parquet",
        tmp_path / "amazon_polarity_2.parquet",
    ]
    datasets = [FakeDataset([1, 2]), FakeDataset([3]), FakeDataset([4, 5, 6])]
    read = Mock(side_effect=datasets)

    monkeypatch.setattr(pipeline, "get_shards", lambda path: shards)
    monkeypatch.setattr(pipeline.ray.data, "read_parquet", read)
    configure_register_time(monkeypatch)
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: Mock())

    result = pipeline.run_ray_data(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        batch_size=2,
        early_stop=2,
        model_kwargs={},
    )

    assert read.call_count == 2
    assert result["records_processed"] == 3


def test_skip_existing_output(
    monkeypatch, tmp_path
):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    output_path = output_dir / "gazeta_0.parquet"
    output_path.touch()
    shard = tmp_path / "gazeta_0.parquet"

    read = Mock()
    metrics = Mock()
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [shard])
    monkeypatch.setattr(pipeline.ray.data, "read_parquet", read)
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)

    result = pipeline.run_ray_data(
        tmp_path / "input", output_dir, tmp_path / "tb", {}, model_kwargs={}
    )

    read.assert_not_called()
    assert result["records_processed"] == 0
    metrics.log_throughput.assert_not_called()
    metrics.close.assert_called_once_with()


def test_empty_shards(
    monkeypatch, tmp_path
):
    metrics = Mock()
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)

    result = pipeline.run_ray_data(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        model_kwargs={},
    )

    assert result["records_processed"] == 0
    assert result["throughput_records_per_second"] == 0
    metrics.log.assert_any_call("performance/throughput", 0.0)
    metrics.close.assert_called_once_with()


def test_zero_elapsed(
    monkeypatch, tmp_path
):
    metrics = Mock()
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)
    monkeypatch.setattr(pipeline.time, "perf_counter", lambda: 5.0)

    result = pipeline.run_ray_data(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        model_kwargs={},
    )

    assert result["elapsed_seconds"] == 0
    assert result["throughput_records_per_second"] == 0
    metrics.log.assert_any_call("performance/throughput", 0.0)


def test_directory_separators(
    monkeypatch, tmp_path
):
    seen = {}
    def get_shards(path):
        seen["input"] = path
        return []

    monkeypatch.setattr(pipeline, "get_shards", get_shards)
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: Mock())

    # Use an empty shard list so no Ray Dataset methods are needed.
    pipeline.run_ray_data(
        r"some\input",
        r"some\output",
        tmp_path / "tb",
        {},
        model_kwargs={},
    )

    assert seen["input"] == "some/input"
