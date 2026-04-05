"""Configuration for the local LLM HTTP client (Ollama-compatible API)."""

import os

OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "phi3:mini")
