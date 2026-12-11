from __future__ import annotations

from citewise.config import Settings
from citewise.llm.base import AnswerGenerator
from citewise.llm.extractive import ExtractiveGenerator
from citewise.llm.openai_compat import OpenAICompatibleGenerator
from citewise.retrieval.embeddings import Embedder, HashingEmbedder, OpenAIEmbedder


class ConfigError(RuntimeError):
    pass


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "openai":
        if not settings.openai_api_key:
            raise ConfigError("CITEWISE_EMBEDDER=openai requires CITEWISE_OPENAI_API_KEY")
        return OpenAIEmbedder(
            settings.openai_api_key,
            settings.openai_base_url,
            settings.openai_embedding_model,
            settings.embedding_dim,
        )
    return HashingEmbedder(settings.embedding_dim)


def build_generator(settings: Settings) -> AnswerGenerator:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ConfigError("CITEWISE_LLM_PROVIDER=openai requires CITEWISE_OPENAI_API_KEY")
        return OpenAICompatibleGenerator(
            settings.openai_api_key, settings.openai_base_url, settings.openai_model
        )
    return ExtractiveGenerator()
