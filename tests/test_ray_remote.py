from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from text_inference.pipelines import ray_remote as pipeline


def test_skip_existing_output(tmp_path, monkeypatch):
    input_path = tmp_path / "gazeta_part-000.parquet"
    output_path = tmp_path / "already_done.parquet"
    output_path.touch()

    get_model = Mock()
    monkeypatch.setattr(pipeline, "get_model", get_model)

    result = pipeline.process_shard._function(
        str(input_path),
        str(output_path),
        model_config={},
        batch_size=2,
        model_kwargs={},
    )

    assert result is None
    get_model.assert_not_called()


def test_batch_process(monkeypatch, tmp_path):
    input_path = tmp_path / "ag_news_000.parquet"
    output_path = tmp_path / "out.parquet"
    records = [{"id": i} for i in range(5)]
    model = object()
    batches = []

    monkeypatch.setattr(pipeline, "get_model", Mock(return_value=model))
    monkeypatch.setattr(
        pipeline,
        "register_time_mt",
        lambda func, *args: (func(*args), 0.25),
    )
    monkeypatch.setattr(pipeline, "read_parquet", Mock(return_value=records))

    def process_batch(batch, passed_model, dataset_name, **kwargs):
        batches.append((batch, passed_model, dataset_name, kwargs))
        return [{"result": item["id"]} for item in batch]

    write = Mock()
    monkeypatch.setattr(pipeline, "process_batch", process_batch)
    monkeypatch.setattr(pipeline, "write_parquet", write)
    monkeypatch.setattr(
        pipeline.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_actor_id=lambda: "worker-1"),
    )
    monkeypatch.setattr(
        pipeline.psutil,
        "Process",
        lambda _pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=2 * 1024 * 1024)),
    )
    monkeypatch.setattr(pipeline, "log_mt", Mock())

    result = pipeline.process_shard._function(
        str(input_path), str(output_path), {"name": "model"}, 2, {"temperature": 0}
    )

    assert [len(batch[0]) for batch in batches] == [2, 2, 1]
    assert all(batch[1] is model for batch in batches)
    assert all(batch[2] == "ag_news" for batch in batches)
    assert all(batch[3] == {"temperature": 0} for batch in batches)

    assert write.call_count == 1

    assert result["total"] == 5
    assert result["read_time"] == 0.25
    assert result["write_time"] == 0.25
    assert result["memory"] == 2
    assert result["total_time"] >= 0


@pytest.mark.parametrize(
    ("filename", "expected_dataset"),
    [
        ("gazeta_000.parquet", "gazeta"),
        ("ag_news_000.parquet", "ag_news"),
        ("amazon_polarity_000.parquet", "amazon_polarity"),
    ],
)
def test_dataset_detection(monkeypatch, tmp_path, filename, expected_dataset):
    input_path = tmp_path / filename
    output_path = tmp_path / "output.parquet"

    monkeypatch.setattr(pipeline, "get_model", lambda config: "model")
    monkeypatch.setattr(pipeline, "register_time_mt", lambda func, *args: (func(*args), 0.1))
    monkeypatch.setattr(pipeline, "read_parquet", lambda path: [{"text": "hello"}])
    seen = []

    def process_batch(records, model, dataset_name, **kwargs):
        seen.append(dataset_name)
        return records

    monkeypatch.setattr(pipeline, "process_batch", process_batch)
    monkeypatch.setattr(pipeline, "write_parquet", Mock())
    monkeypatch.setattr(
        pipeline.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_actor_id=lambda: "worker"),
    )
    monkeypatch.setattr(
        pipeline.psutil,
        "Process",
        lambda _pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1024 * 1024)),
    )
    monkeypatch.setattr(pipeline, "log_mt", Mock())

    pipeline.process_shard._function(str(input_path), str(output_path), {}, 10, {})

    assert seen == [expected_dataset]


def test_metrics_logging(monkeypatch, tmp_path):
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

    remote_task = Mock()
    remote_task.options.return_value.remote.side_effect = [
        "future-1",
        "future-2",
    ]

    def get_fn(obj):
        return obj

    monkeypatch.setattr(pipeline, "process_shard", remote_task)
    monkeypatch.setattr(pipeline.ray.util, "as_completed", lambda futures: results)
    monkeypatch.setattr(pipeline.ray, "get", lambda obj: get_fn(obj))

    ray_init = Mock()
    monkeypatch.setattr(pipeline.ray, "init", ray_init)
    monkeypatch.setenv("RAY_CLIENT_PORT", "10001")

    result = pipeline.run_ray_remote(
        input_dir,
        output_dir,
        tb_dir,
        {"model": "test"},
        batch_size=8,
        max_retries=2,
        model_kwargs={"temperature": 0},
    )

    ray_init.assert_called_once_with("ray://localhost:10001")
    metrics_factory.assert_called_once_with(tb_dir)
    assert remote_task.options.call_count == 2
    assert remote_task.options.call_args_list == [
        call(max_retries=2, num_cpus=4),
        call(max_retries=2, num_cpus=4),
    ]
    assert remote_task.options.return_value.remote.call_args_list == [
        call(
            str(shards[0]),
            str(output_dir / shards[0].name),
            {"model": "test"},
            8,
            {"temperature": 0},
        ),
        call(
            str(shards[1]),
            str(output_dir / shards[1].name),
            {"model": "test"},
            8,
            {"temperature": 0},
        ),
    ]

    assert result["backend"] == "ray_remote"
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

    metrics.log_throughput.assert_has_calls([call(3, 1.0, 0), call(2, 2.0, 1)])
    metrics.close.assert_called_once_with()


def test_early_stop(monkeypatch, tmp_path):
    shards = [tmp_path / f"gazeta_{index}.parquet" for index in range(3)]
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: Mock())
    monkeypatch.setattr(pipeline, "get_shards", lambda path: shards)
    monkeypatch.setattr(pipeline.ray, "init", Mock())
    monkeypatch.setattr(pipeline.ray.util, "as_completed", lambda futures: [])

    remote_task = Mock()
    remote_task.options.return_value.remote.return_value = "future"
    monkeypatch.setattr(pipeline, "process_shard", remote_task)

    pipeline.run_ray_remote(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        early_stop=1,
        model_kwargs={},
    )

    assert remote_task.options.return_value.remote.call_count == 1


def test_skipping_empty(monkeypatch, tmp_path):
    metrics = Mock()

    def get_fn(obj):
        return None

    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline.ray, "init", Mock())
    monkeypatch.setattr(pipeline.ray.util, "as_completed", lambda futures: [None, {}])
    monkeypatch.setattr(pipeline.ray, "get", lambda obj: get_fn(obj))

    remote_task = Mock()
    monkeypatch.setattr(pipeline, "process_shard", remote_task)

    result = pipeline.run_ray_remote(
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


def test_zero_elapsed(monkeypatch, tmp_path):
    metrics = Mock()
    monkeypatch.setattr(pipeline, "MetricsLogger", lambda path: metrics)
    monkeypatch.setattr(pipeline, "get_shards", lambda path: [])
    monkeypatch.setattr(pipeline.ray, "init", Mock())
    monkeypatch.setattr(pipeline.ray.util, "as_completed", lambda futures: [])
    monkeypatch.setattr(pipeline.time, "perf_counter", lambda: 10.0)

    result = pipeline.run_ray_remote(
        tmp_path / "input",
        tmp_path / "output",
        tmp_path / "tb",
        {},
        model_kwargs={},
    )

    assert result["elapsed_seconds"] == 0
    assert result["throughput_records_per_second"] == 0
    metrics.log.assert_any_call("performance/throughput", 0.0)
