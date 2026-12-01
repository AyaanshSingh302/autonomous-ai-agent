"""Provider factory for LLM reasoning and embedding backends."""

from __future__ import annotations

from aegis_secops.config import AegisConfig
from aegis_secops.llm.anthropic_client import AnthropicClient
from aegis_secops.llm.base import EmbeddingProvider, LLMProvider, LocalFeatureEmbedder
from aegis_secops.llm.gemini_client import GeminiClient, GeminiEmbeddingClient
from aegis_secops.llm.openai_client import OpenAIClient, OpenAIEmbeddingClient


def create_llm_provider(config: AegisConfig) -> LLMProvider:
    config.validate()
    if config.provider in {"openai", "openai_compatible"}:
        return OpenAIClient(
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url or "https://api.openai.com/v1",
            timeout_s=config.request_timeout_s,
        )
    if config.provider == "gemini":
        return GeminiClient(
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url or "https://generativelanguage.googleapis.com/v1beta",
            timeout_s=config.request_timeout_s,
        )
    if config.provider == "anthropic":
        return AnthropicClient(
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url or "https://api.anthropic.com/v1",
            timeout_s=config.request_timeout_s,
        )
    raise ValueError(f"Unsupported provider: {config.provider}")


def create_embedding_provider(config: AegisConfig) -> EmbeddingProvider:
    """Use remote provider embeddings when AEGIS_EMBEDDING_MODEL is set, else local vectors."""
    if config.embedding_model:
        if config.provider in {"openai", "openai_compatible"} and config.api_key:
            return OpenAIEmbeddingClient(
                api_key=config.api_key,
                model=config.embedding_model,
                base_url=config.base_url or "https://api.openai.com/v1",
            )
        if config.provider == "gemini" and config.api_key:
            return GeminiEmbeddingClient(
                api_key=config.api_key,
                model=config.embedding_model,
                base_url=config.base_url or "https://generativelanguage.googleapis.com/v1beta",
            )
    return LocalFeatureEmbedder(dim=256)
