import numpy as np
from text_inference.processing import process_batch


class MockModel:
    def __call__(self, texts, dataset_name, *args, **kwargs):
        return np.asarray([len(text) for text in texts], dtype=np.float32)


def test_empty_batch():
    assert process_batch([], MockModel(), "test") == []

def test_process_batch():
    batch = [
        {"id": "a", "source": "mock", "text": "hello"},
        {"id": "b", "source": "mock", "text": "world!"},
    ]
    result = process_batch(batch, MockModel(), "test")

    assert [row["id"] for row in result] == ["a", "b"]
    assert [row["output"] for row in result] == [5.0, 6.0]
    assert [row["text"] for row in result] == ["hello", "world!"]

