from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from text_inference.pipelines import multiprocessing as pipeline


def test_skip_existing_output(tmp_path, monkeypatch):
    input_path = tmp_path / "gazeta_part-000.parquet"
    output_path = tmp_path / "already_done.parquet"
    output_path.touch()

    get_model = Mock()
    monkeypatch.setattr(pipeline, "get_model", get_model)

    result = pipeline.process_shard(
        str(input_path), str(output_path), config={}, batch_size=2,
        model_kwargs={},
    )

    assert result is None
    get_model.assert_not_called()


def test_batch_process(
    tmp_path, monkeypatch
):
    input_path = tmp_path / "gazeta_part-000.parquet"
    output_path = tmp_path / "result.parquet"
    records = [{"id": i, "text": f"text-{i}"} for i in range(5)]
    model = object()
    written = {}
    batch_calls = []

    monkeypatch.setattr(pipeline, "get_model", Mock(return_value=model))
    monkeypatch.setattr(pipeline, "read_parquet", Mock(return_value=records))

    def timed_call(func, *args, **kwargs):
        return func(*args, **kwargs), 0.125

    monkeypatch.setattr(pipeline, "register_time_mt", timed_call)

    def fake_process_batch(batch, passed_model, dataset_name, **kwargs):
        batch_calls.append((batch, passed_model, dataset_name, kwargs))
        return [{"id": row["id"], "dataset": dataset_name} for row in batch]

    monkeypatch.setattr(pipeline, "process_batch", fake_process_batch)

    def fake_write_parquet(rows, path):
        written["rows"] = rows
        written["path"] = path

    monkeypatch.setattr(pipeline, "write_parquet", fake_write_parquet)
    monkeypatch.setattr(pipeline, "log_mt", Mock())

    process = Mock()
    process.memory_info.return_value.rss = 42 * 1024**2
    monkeypatch.setattr(pipeline.psutil, "Process", Mock(return_value=process))

    result = pipeline.process_shard(
        str(input_path),
        str(output_path),
        config={"model": "test"},
        batch_size=2,
        model_kwargs={"temperature": 0.3},
    )

    assert len(batch_calls) == 3
    assert [len(call[0]) for call in batch_calls] == [2, 2, 1]
    assert all(call[1] is model for call in batch_calls)
    assert all(call[2] == "gazeta" for call in batch_calls)
    assert all(call[3] == {"temperature": 0.3} for call in batch_calls)

    assert written["path"] == str(output_path)
    assert [row["id"] for row in written["rows"]] == list(range(5))
    assert result["total"] == 5
    assert result["read_time"] == pytest.approx(0.125)
    assert result["write_time"] == pytest.approx(0.125)


@pytest.mark.parametrize(
    ("filename", "expected_dataset"),
    [
        ("gazeta_000.parquet", "gazeta"),
        ("ag_news_000.parquet", "ag_news"),
        ("amazon_polarity_000.parquet", "amazon_polarity"),
    ],
)
def test_dataset_detection(
    monkeypatch, tmp_path, filename, expected_dataset
):
    input_path = tmp_path / filename
    output_path = tmp_path / "output.parquet"

    monkeypatch.setattr(pipeline, "get_model", lambda config: "model")
    monkeypatch.setattr(
        pipeline, "register_time_mt", lambda func, *args: (func(*args), 0.1)
    )
    monkeypatch.setattr(pipeline, "read_parquet", lambda path: [{"text": "hello"}])
    seen = []

    def process_batch(records, model, dataset_name, **kwargs):
        seen.append(dataset_name)
        return records

    monkeypatch.setattr(pipeline, "process_batch", process_batch)
    monkeypatch.setattr(pipeline, "write_parquet", Mock())

    monkeypatch.setattr(
        pipeline.psutil,
        "Process",
        lambda _pid: SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=1024 * 1024)
        ),
    )
    monkeypatch.setattr(pipeline, "log_mt", Mock())

    pipeline.process_shard(
        str(input_path), str(output_path), {}, 10, {}
    )

    assert seen == [expected_dataset]


def test_metrics_logging(
    monkeypatch, tmp_path
):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    tb_dir = tmp_path / "tb"
    shards = [
        input_dir / "gazeta_000.parquet",
        input_dir / "ag_news_000.parquet",
    ]
    results = [
        {
            "total": 3,
            "read_time": 0.1,
            "write_time": 0.2,
            "total_time": 1.0,
            "memory": 50.0,
        },
        {
            "total": 2,
            "read_time": 0.3,
            "write_time": 0.4,
            "total_time": 2.0,
            "memory": 60.0,
        },
    ]

    metrics = Mock()
    metrics_factory = Mock(return_value=metrics)
    monkeypatch.setattr(pipeline, "MetricsLogger", metrics_factory)
    monkeypatch.setattr(pipeline, "get_shards", lambda path: shards)

    task = Mock()
    f1 = Mock()
    f2 = Mock()
    f1.result.return_value = results[0]
    f2.result.return_value = results[1]

    monkeypatch.setattr(pipeline, "process_shard", task)
    monkeypatch.setattr(pipeline, "as_completed", lambda futures: [f1, f2])


    result = pipeline.run_multiprocessing(
        input_dir,
        output_dir,
        tb_dir,
        {"model": "test"},
        batch_size=8,
        model_kwargs={"temperature": 0},
    )


    metrics_factory.assert_called_once_with(tb_dir)

    assert result["backend"] == "multiprocessing"
    assert result["records_processed"] == 5
    assert result["elapsed_seconds"] >= 0
    assert result["throughput_records_per_second"] >= 0

    assert metrics.log.call_args_list == [
        call("performance/shard_reading_time", 0.1, 0),
        call("performance/shard_writing_time", 0.2, 0),
        call("memory/stack_size_mb", 50.0, 0),
        call("performance/shard_reading_time", 0.3, 1),
        call("performance/shard_writing_time", 0.4, 1),
        call("memory/stack_size_mb", 60.0, 1),
        call("performance/execution_time", pytest.approx(result["elapsed_seconds"])),
        call(
            "performance/throughput",
            pytest.approx(5 / result["elapsed_seconds"]),
        ),
    ]

    metrics.log_throughput.assert_has_calls(
        [call(3, 1.0, 0), call(2, 2.0, 1)]
    )
    metrics.close.assert_called_once_with()


def test_early_stop(
    monkeypatch, tmp_path
):
    shards = [
        tmp_path / f"gazeta_{index}.parquet"
        for index in range(3)
    ]
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: Mock())
    monkeypatch.setattr(pipeline, "get_shards", lambda path: shards)
    monkeypatch.setattr(pipeline, "as_completed", lambda futures: [])

    task = Mock()
    task.return_value = "future"
    monkeypatch.setattr(pipeline, "process_shard", task)

    executor = Mock()
    executor.__enter__ = Mock(return_value=executor)
    executor.__exit__ = Mock(return_value=False)
    executor.submit.side_effect = lambda function, *args: function(*args)

    monkeypatch.setattr(
        pipeline, "ProcessPoolExecutor", lambda max_workers: executor
    )

    pipeline.run_multiprocessing(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        early_stop=1,
        model_kwargs={},
    )

    assert task.call_count == 1

def test_skipping_empty(
    monkeypatch, tmp_path
):
    metrics = Mock()

    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline, "as_completed", lambda futures: [])

    task = Mock()
    monkeypatch.setattr(pipeline, "process_shard", task)

    result = pipeline.run_multiprocessing(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        model_kwargs={},
    )

    assert result["records_processed"] == 0
    assert result["throughput_records_per_second"] == 0
    metrics.log_throughput.assert_not_called()
    metrics.close.assert_called_once_with()

def test_zero_elapsed(
    monkeypatch, tmp_path
):
    metrics = Mock()
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline, "as_completed", lambda futures: [])
    monkeypatch.setattr(pipeline.time, "perf_counter", lambda: 10.0)

    result = pipeline.run_multiprocessing(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        model_kwargs={},
    )

    assert result["elapsed_seconds"] == 0
    assert result["throughput_records_per_second"] == 0
    metrics.log.assert_any_call("performance/throughput", 0.0)