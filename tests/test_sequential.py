from unittest.mock import Mock

import pytest

from text_inference.pipelines import sequential as pipeline


def configure_register_time(monkeypatch):
    """Execute the wrapped function and retain the timing-call arguments."""
    calls = []

    def register_time(func, metrics_logger, metric_name, step, *args):
        calls.append((func, metrics_logger, metric_name, step, args))
        return func(*args)

    monkeypatch.setattr(pipeline, "register_time", register_time)
    return calls


def test_process_batches(
    monkeypatch, tmp_path
):
    shard = tmp_path / "gazeta_000.parquet"
    records = [{"id": i} for i in range(5)]
    model = object()
    metrics = Mock()
    batch_calls = []

    monkeypatch.setattr(pipeline, "get_shards", lambda input_dir: [shard])
    monkeypatch.setattr(pipeline, "read_parquet", lambda path: records)
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)
    register_calls = configure_register_time(monkeypatch)

    def process_batch(batch, passed_model, dataset_name, **kwargs):
        batch_calls.append((batch, passed_model, dataset_name, kwargs))
        return [{"prediction": item["id"]} for item in batch]

    monkeypatch.setattr(pipeline, "process_batch", process_batch)

    result = pipeline.run_sequential(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        model,
        batch_size=2,
        model_kwargs={"temperature": 0.1},
    )

    assert [len(item[0]) for item in batch_calls] == [2, 2, 1]
    assert all(item[1] is model for item in batch_calls)
    assert all(item[2] == "gazeta" for item in batch_calls)
    assert all(item[3] == {"temperature": 0.1} for item in batch_calls)

    expected_processed = [{"prediction": i} for i in range(5)]
    assert [entry[2] for entry in register_calls] == [
        "performance/shard_reading_time",
        "performance/shard_writing_time",
    ]
    assert register_calls[0][4] == (shard,)
    assert register_calls[1][4] == (
        expected_processed,
        tmp_path / "output" / shard.name,
    )

    assert result["backend"] == "sequential"
    assert result["records_processed"] == 5
    assert result["elapsed_seconds"] >= 0
    assert result["throughput_records_per_second"] >= 0

    metrics.log_throughput.assert_called_once()
    metrics.log_memory.assert_called_once_with(0)
    metrics.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("filename", "expected_dataset"),
    [
        ("gazeta_train.parquet", "gazeta"),
        ("ag_news_train.parquet", "ag_news"),
        ("amazon_polarity_train.parquet", "amazon_polarity"),
    ],
)
def test_dataset_detection(
    monkeypatch, tmp_path, filename, expected_dataset
):
    shard = tmp_path / filename
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [shard])
    monkeypatch.setattr(pipeline, "read_parquet", lambda path: [{"id": 1}])
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: Mock())
    configure_register_time(monkeypatch)

    seen = []

    def process_batch(records, model, dataset_name, **kwargs):
        seen.append(dataset_name)
        return records

    monkeypatch.setattr(pipeline, "process_batch", process_batch)

    pipeline.run_sequential(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        model=object(),
        model_kwargs={},
    )

    assert seen == [expected_dataset]


def test_skip_existing_output(
    monkeypatch, tmp_path
):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    shard = tmp_path / "ag_news_000.parquet"
    (output_dir / shard.name).touch()

    read = Mock()
    process = Mock()
    metrics = Mock()

    monkeypatch.setattr(pipeline, "get_shards", lambda path: [shard])
    monkeypatch.setattr(pipeline, "read_parquet", read)
    monkeypatch.setattr(pipeline, "process_batch", process)
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)

    result = pipeline.run_sequential(
        tmp_path / "input",
        output_dir,
        tmp_path / "tb",
        model=object(),
        model_kwargs={},
    )

    read.assert_not_called()
    process.assert_not_called()
    assert result["records_processed"] == 0
    metrics.log_throughput.assert_not_called()
    metrics.close.assert_called_once_with()


def test_early_stopping(
    monkeypatch, tmp_path
):
    shards = [
        tmp_path / "gazeta_0.parquet",
        tmp_path / "ag_news_1.parquet",
        tmp_path / "amazon_polarity_2.parquet",
    ]
    read = Mock(return_value=[{"test": [1, 2]}, {"test": [3]}, {"test": [4, 5]}])
    monkeypatch.setattr(pipeline, "get_shards", lambda path: shards)
    monkeypatch.setattr(pipeline, "read_parquet", read)
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: Mock())
    configure_register_time(monkeypatch)
    monkeypatch.setattr(pipeline, "process_batch", lambda batch, *a, **k: batch)

    result = pipeline.run_sequential(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        model=object(),
        batch_size=2,
        model_kwargs={},
        early_stop=2,
    )

    assert read.call_count == 2
    assert result["records_processed"] == 6


def test_empty_shards(
    monkeypatch, tmp_path
):
    metrics = Mock()
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)

    result = pipeline.run_sequential(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        model=object(),
        model_kwargs={},
    )

    assert result["backend"] == "sequential"
    assert result["records_processed"] == 0
    assert result["elapsed_seconds"] >= 0
    assert result["throughput_records_per_second"] >= 0
    metrics.log.assert_any_call("performance/throughput", 0.0)
    metrics.close.assert_called_once_with()


def test_zero_elapsed(
    monkeypatch, tmp_path
):
    metrics = Mock()
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)
    monkeypatch.setattr(pipeline.time, "perf_counter", lambda: 10.0)

    result = pipeline.run_sequential(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        model=object(),
        model_kwargs={},
    )

    assert result["elapsed_seconds"] == 0
    assert result["throughput_records_per_second"] == 0
    metrics.log.assert_any_call("performance/throughput", 0.0)
