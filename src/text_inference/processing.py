from __future__ import annotations

from typing import Protocol, Sequence

from text_inference.config import ModelConfig
from text_inference.model import EmbeddingModel, TextModel


class Model(Protocol):
    def __call__(self, texts: list[str], dataset_name: str, **kwargs): ...


def process_batch(
    batch: Sequence[dict], model: Model, dataset_name: str, *args, **kwargs
) -> list[dict]:

    texts = [row["text"] for row in batch]
    output = model(texts, dataset_name, *args, **kwargs)

    result = []

    for i, out in enumerate(output):
        result.append(dict(batch[i]))
        result[i]["output"] = out

    return result


class BatchProcessor:
    model: EmbeddingModel | TextModel

    def __init__(self, config: ModelConfig, model_type: str = "embeddings"):

        if model_type == "embeddings":
            self.model = EmbeddingModel(config)
        else:
            self.model = TextModel(config)

    def __call__(self, batch: dict, dataset_name: str, *args, **kwargs):
        texts = batch["text"]
        output = self.model(texts, dataset_name, *args, **kwargs)

        batch["output"] = output
        return batch
