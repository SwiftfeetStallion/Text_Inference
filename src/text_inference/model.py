from __future__ import annotations

#from sentence_transformers import SentenceTransformer
#from transformers import AutoTokenizer, AutoModelForCausalLM

from openai import OpenAI
from text_inference.config import ModelConfig
import logging


#class EmbeddingModel:
#
#    def __init__(self, model_name: str = "intfloat/multilingual-e5-small",
#                 device: str = "cpu"):
#
#        self.model = SentenceTransformer(model_name, device=device)
#
#    def __call__(self, texts: list[str], dataset_name: str="amazon_polarity", **kwargs):
#        """ kwargs: normalize_embeddings, ... - arguments for model.encode """
#
#        preprocessed = ["passage: " + text for text in texts]
#        return self.model.encode(preprocessed, **kwargs)

class EmbeddingModel:

    def __init__(self, config: ModelConfig):

        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            max_retries=config.max_retries,
            timeout=config.timeout)

        self.model_name = config.model_name

        self.logger = logging.getLogger(__name__) 
        self.logger.info(f"Initialized embedding model {self.model_name}")

    def __call__(self, texts: list[str], dataset_name: str="amazon_polarity", **kwargs):
        """ kwargs: normalize_embeddings, ... - arguments for model.encode """

        preprocessed = ["passage: " + text for text in texts]

        response = self.client.embeddings.create(
            model=self.model_name,
            input=preprocessed,
            **kwargs
        )

        self.logger.debug(f"API response: {response}")

        embeddings = [item.embedding for item in response.data]
        return embeddings




#class LanguageModel:
#    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
#                 device: str = "cpu"):
#        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
#        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device)
#
#    def __call__(self, texts: list[str], dataset_name: str="amazon_polarity", **kwargs):
#        """ kwargs: max_new_tokens, ... - arguments for model.generate """
#
#        if dataset_name == "amazon_polarity":
#            class_names = ["positive", "negative"]
#        else:
#            class_names = ["world", "sports", "business", "sci/tech"]
#
#        system_prompt = f"""You are provided with a number of texts extracted from different sources.
#        Please, read the texts and classify them into following categories: {class_names}. Answer only with
#        a number corresponding to the chosen class name (numeration starts from zero).
#        """
#        messages = []
#        for text in texts:
#            messages.append([
#                {"role": "system", "content": system_prompt},
#                {"role": "user", "content": text}
#            ])
#
#        inputs = self.tokenizer.apply_chat_template(
#            messages, add_generation_prompt=True, padding=True,
#            tokenize=True, return_tensors="pt").to(self.model.device)
#
#        outputs = self.model.generate(**inputs, **kwargs)
#        return self.tokenizer.decode(outputs[:, inputs["input_ids"].shape[-1]:],
#                                     skip_special_tokens=True)



        
class TextModel:
    def __init__(self, config: ModelConfig):
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            max_retries=config.max_retries,
            timeout=config.timeout)

        self.logger = logging.getLogger(__name__)
        self.model_name = config.model_name

        self.logger.info(f"Initialized text model {self.model_name}")

    def __call__(self, texts: list[str], dataset_name: str="amazon_polarity", **kwargs):
        """ kwargs: max_new_tokens, ... - arguments for model.generate """

        if dataset_name == "amazon_polarity":
            class_names = ["positive", "negative"]
        else:
            class_names = ["world", "sports", "business", "sci/tech"]

        system_prompt = f"""You are provided with a number of texts extracted from different sources.
        Please, read the texts and classify them into following categories: {class_names}.
        Answer only with a number corresponding to the chosen class name (numeration starts from zero).
        Return a JSON array.
        """
        messages = [{"role": "system", "content": system_prompt}]
        messages.append(
            {"role": "user", "content": str(
                [{"id": id, "text": text} for id, text in enumerate(texts)])})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            **kwargs
        )

        self.logger.debug(f"API response: {response}")

        return response.choices[0].message.content