"""Local LLM: Ollama-backed FastAPI service and async client helper."""

from component_a_llm.client import OllamaError, generate_completion
from component_a_llm.config import OLLAMA_BASE_URL, OLLAMA_MODEL

__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OllamaError",
    "generate_completion",
]
