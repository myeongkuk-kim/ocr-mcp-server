import base64
import mimetypes
import os
from pathlib import Path

import httpx
import ollama

# Backend: "openai" or "ollama"
VLM_BACKEND = os.environ.get("VLM_BACKEND", "ollama")

# Ollama settings
DEFAULT_MODEL = os.environ.get("VLM_MODEL", "moondream")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# OpenAI settings
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")

_client = ollama.Client(host=OLLAMA_HOST)
_async_client = ollama.AsyncClient(host=OLLAMA_HOST)


def _load_image_bytes(image_source: str) -> bytes:
    """Load image from file path or URL, return raw bytes."""
    if image_source.startswith(("http://", "https://")):
        resp = httpx.get(image_source, follow_redirects=True, timeout=30)
        resp.raise_for_status()
        return resp.content

    path = Path(image_source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return path.read_bytes()


def _image_data_url(image_source: str, image_bytes: bytes) -> str:
    """Build a data URL for base64-encoded image bytes."""
    mime, _ = mimetypes.guess_type(image_source)
    if not mime:
        mime = "image/png"
    b64 = base64.b64encode(image_bytes).decode()
    return f"data:{mime};base64,{b64}"


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

def query_vlm(image_source: str, prompt: str, model: str | None = None) -> str:
    """Send an image + prompt to the Ollama VLM and return the text response (sync)."""
    model = model or DEFAULT_MODEL
    image_bytes = _load_image_bytes(image_source)
    image_b64 = base64.b64encode(image_bytes).decode()

    response = _client.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64],
            }
        ],
    )
    return response.message.content


async def aquery_vlm(image_source: str, prompt: str, model: str | None = None) -> str:
    """Async: route to the configured backend."""
    if VLM_BACKEND == "openai":
        return await _aquery_openai(image_source, prompt, model)
    return await _aquery_ollama(image_source, prompt, model)


# ---------------------------------------------------------------------------
# Ollama async
# ---------------------------------------------------------------------------

async def _aquery_ollama(image_source: str, prompt: str, model: str | None = None) -> str:
    model = model or DEFAULT_MODEL
    image_bytes = _load_image_bytes(image_source)
    image_b64 = base64.b64encode(image_bytes).decode()

    response = await _async_client.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64],
            }
        ],
    )
    return response.message.content


# ---------------------------------------------------------------------------
# OpenAI async
# ---------------------------------------------------------------------------

async def _aquery_openai(image_source: str, prompt: str, model: str | None = None) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI()  # reads OPENAI_API_KEY from env
    model = model or OPENAI_MODEL
    image_bytes = _load_image_bytes(image_source)
    data_url = _image_data_url(image_source, image_bytes)

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    )
    return response.choices[0].message.content
