"""FastAPI app exposing a single async completion endpoint backed by Ollama."""

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from component_a_llm.client import OllamaError, generate_completion
from component_a_llm.config import OLLAMA_BASE_URL, OLLAMA_MODEL


class CompleteRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Full prompt text sent to the model.")
    model: str | None = Field(
        default=None,
        description="Optional model tag; defaults to OLLAMA_MODEL env or built-in default.",
    )


class CompleteResponse(BaseModel):
    answer: str
    latency_ms: float = Field(..., description="Wall-clock time for the Ollama round trip, in ms.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    timeout = httpx.Timeout(600.0, connect=30.0)
    async with httpx.AsyncClient(base_url=OLLAMA_BASE_URL, timeout=timeout) as client:
        app.state.http = client
        yield


app = FastAPI(title="Local LLM API", lifespan=lifespan)


@app.post("/complete", response_model=CompleteResponse)
async def complete(body: CompleteRequest) -> CompleteResponse:
    """Run generation asynchronously; response includes timing in milliseconds."""
    client: httpx.AsyncClient = app.state.http
    try:
        answer, latency_ms = await generate_completion(
            body.prompt,
            model=body.model,
            base_url=str(client.base_url).rstrip("/"),
            client=client,
        )
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return CompleteResponse(answer=answer, latency_ms=round(latency_ms, 3))


def main() -> None:
    import uvicorn

    uvicorn.run(
        "component_a_llm.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
