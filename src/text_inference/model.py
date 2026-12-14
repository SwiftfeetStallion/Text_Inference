from __future__ import annotations

import json
import logging

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from text_inference.config import ModelConfig


class EmbeddingModel:
    def __init__(self, config: ModelConfig):

        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            max_retries=config.max_retries,
            timeout=config.timeout,
        )

        self.model_name = config.model_name

        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized embedding model {self.model_name}")

    def __call__(self, texts: list[str], dataset_name: str = "amazon_polarity", **kwargs):
        """kwargs: normalize_embeddings, ... - arguments for model.encode"""

        preprocessed = ["passage: " + text for text in texts]

        response = self.client.embeddings.create(
            model=self.model_name, input=preprocessed, **kwargs
        )

        self.logger.debug(f"API response: {response}")

        embeddings = [item.embedding for item in response.data]
        return embeddings


class TextModel:
    def __init__(self, config: ModelConfig):
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            max_retries=config.max_retries,
            timeout=config.timeout,
        )

        self.logger = logging.getLogger(__name__)
        self.model_name = config.model_name

        self.logger.info(f"Initialized text model {self.model_name}")

    def __call__(self, texts: list[str], dataset_name: str = "amazon_polarity", **kwargs):
        """kwargs: max_new_tokens, ... - arguments for model.generate"""

        if dataset_name == "amazon_polarity":
            class_names = ["positive", "negative"]
        else:
            class_names = ["world", "sports", "business", "sci/tech"]

        system_prompt = f"""You are provided with a number of texts from different sources.
        Please, read the texts and classify them into following categories: {class_names}.
        Answer only with a number corresponding to the chosen class name
        (numeration starts from zero).
        Return a JSON array.

        Example:
        Input texts: [
        'id': 1, 'text': 'I love football',
        'id': 2, 'text': 'he has started his own business today', 
        'id': 3, 'text': 'A basketball team has shown amazing results']

        Your answer: [1, 2, 1]
        """
        messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system_prompt}]
        messages.append(
            {
                "role": "user",
                "content": str([{"id": id, "text": text[:500]} for id, text in enumerate(texts)]),
            }
        )

        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, **kwargs
        )

        self.logger.debug(f"API response: {response}")

        return json.loads(response.choices[0].message.content)
