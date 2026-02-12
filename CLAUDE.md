# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OCR MCP Server — an MCP (Model Context Protocol) server that exposes OCR tools powered by Ollama vision-language models (VLMs). It uses FastMCP mounted on FastAPI with Streamable HTTP transport.

## Commands

```bash
# Install dependencies
pip install -e ".[dev]"

# Run server
python server.py                     # starts on 0.0.0.0:8000

# Run unit/integration tests (no Ollama required)
python -m pytest tests/test_vlm.py tests/test_tools.py tests/test_server.py -v

# Run a single test
python -m pytest tests/test_tools.py::TestParseInvoice::test_returns_vlm_response -v

# Run e2e tests (requires Ollama + moondream model)
python -m pytest tests/test_e2e.py tests/test_e2e_mcp.py -v -s
```

## Architecture

```
server.py          → FastAPI app + FastMCP setup, registers MCP tools, /health endpoint
tools/             → MCP tool implementations (one function per tool)
  ocr.py           → extract_document_structure — document layout/structure extraction
  invoice.py       → parse_invoice — receipt/invoice parsing
utils/
  vlm.py           → Ollama VLM client: image loading (file/URL) and query_vlm()
```

**Request flow:** MCP client → FastAPI `/mcp/` (Streamable HTTP) → FastMCP tool handler → `tools/*.py` → `utils/vlm.query_vlm()` → Ollama API

Each tool module defines a prompt string and a thin wrapper that calls `query_vlm(image_source, prompt, model)`. The VLM client handles base64-encoding images and communicating with Ollama.

## Environment Variables

- `VLM_MODEL` — Ollama model name (default: `moondream`)
- `OLLAMA_HOST` — Ollama server URL (default: `http://localhost:11434`)

## Testing

- Unit tests mock `query_vlm` or `_client` — no Ollama needed
- E2E tests (`test_e2e.py`, `test_e2e_mcp.py`) auto-skip if Ollama is unavailable
- MCP integration tests in `test_server.py` use `FastAPI.TestClient` with module-scoped fixture due to `StreamableHTTPSessionManager.run()` single-call constraint
- `conftest.py` adds project root to `sys.path`
