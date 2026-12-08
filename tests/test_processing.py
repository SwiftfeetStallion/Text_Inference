
import numpy as np

from text_inference import processing


class MockModel:
    def __init__(self, config=None):
        pass
    def __call__(self, texts, dataset_name, *args, **kwargs):
        return np.asarray([len(text) for text in texts], dtype=np.float32)


def test_empty_batch():
    assert processing.process_batch([], MockModel(), "test") == []

def test_process_batch():
    batch = [
        {"id": "a", "source": "mock", "text": "hello"},
        {"id": "b", "source": "mock", "text": "world!"},
    ]
    result = processing.process_batch(batch, MockModel(), "test")

    assert [row["id"] for row in result] == ["a", "b"]
    assert [row["output"] for row in result] == [5.0, 6.0]
    assert [row["text"] for row in result] == ["hello", "world!"]

def test_batch_processor(monkeypatch):
    monkeypatch.setattr(processing, "EmbeddingModel", MockModel)
    monkeypatch.setattr(processing, "TextModel", MockModel)


    batch = {"id": ["a", "b"], "source": ["mock", "mock"], "text": ["hello", "world!"]}

    processor = processing.BatchProcessor("config")
    result = processor(batch, "test_dataset")

    ans = [5.0, 6.0]

    assert all([result["id"][i] == batch["id"][i] for i in range(2)])
    assert all([result["text"][i] == batch["text"][i] for i in range(2)])
    assert all([result["output"][i] == ans[i] for i in range(2)])



