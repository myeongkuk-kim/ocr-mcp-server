"""End-to-end tests via MCP protocol — real Ollama calls.

Requirements:
  - Ollama running at localhost:11434
  - moondream model pulled (`ollama pull moondream`)

Run:  python -m pytest tests/test_e2e_mcp.py -v -s
"""

import importlib
import json
import re

import httpx
import ollama
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw


def _ollama_available() -> bool:
    try:
        r = httpx.get("http://localhost:11434/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _ollama_available(),
    reason="Ollama server not running on localhost:11434",
)


# ---------------------------------------------------------------------------
# SSE parsing helper
# ---------------------------------------------------------------------------

def _parse_sse_response(resp) -> dict:
    """Parse SSE text/event-stream response and extract the JSON-RPC message."""
    text = resp.text
    # Find all 'data: {...}' lines and parse the last message event
    for line in reversed(text.splitlines()):
        if line.startswith("data: "):
            return json.loads(line[6:])
    # Fallback: try direct JSON parse
    return resp.json()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mcp_client():
    """MCP-enabled TestClient with lifespan."""
    import utils.vlm as vlm_mod
    vlm_mod._client = ollama.Client(host=vlm_mod.OLLAMA_HOST)

    import server as srv_mod
    importlib.reload(srv_mod)
    with TestClient(srv_mod.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="module")
def document_image(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("doc")
    img = Image.new("RGB", (400, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), "Project Report", fill="black")
    draw.text((20, 60), "This is a sample document.", fill="black")
    path = tmp_path / "document.png"
    img.save(path)
    return str(path)


@pytest.fixture(scope="module")
def receipt_image(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("receipt")
    img = Image.new("RGB", (300, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), "Coffee Shop", fill="black")
    draw.text((20, 50), "Latte  x1  5000", fill="black")
    draw.text((20, 80), "Total: 5500", fill="black")
    path = tmp_path / "receipt.png"
    img.save(path)
    return str(path)


# ---------------------------------------------------------------------------
# MCP helpers
# ---------------------------------------------------------------------------

def _mcp_init(client) -> dict:
    """Initialize MCP session, return headers with session id."""
    payload = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "e2e-test", "version": "0.1.0"},
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    resp = client.post("/mcp/", json=payload, headers=headers)
    session_id = resp.headers.get("mcp-session-id")
    if session_id:
        headers["mcp-session-id"] = session_id
    return headers


def _mcp_tool_call(client, headers, tool_name: str, arguments: dict):
    """Call an MCP tool and return the parsed JSON-RPC body."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments,
        },
    }
    resp = client.post("/mcp/", json=payload, headers=headers)
    assert resp.status_code == 200
    return _parse_sse_response(resp)


# ---------------------------------------------------------------------------
# E2E Tests — MCP protocol → Ollama
# ---------------------------------------------------------------------------

def test_mcp_list_tools(mcp_client):
    """MCP tools/list should return both OCR tools."""
    headers = _mcp_init(mcp_client)
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }
    resp = mcp_client.post("/mcp/", json=payload, headers=headers)

    assert resp.status_code == 200
    body = _parse_sse_response(resp)
    tool_names = [t["name"] for t in body.get("result", {}).get("tools", [])]
    print(f"\n[MCP tools] {tool_names}")
    assert "ocr_extract_document_structure" in tool_names
    assert "ocr_parse_invoice" in tool_names


def test_mcp_ocr_extract(mcp_client, document_image):
    """[MCP → Ollama] ocr_extract_document_structure via MCP."""
    headers = _mcp_init(mcp_client)
    body = _mcp_tool_call(
        mcp_client, headers,
        "ocr_extract_document_structure",
        {"image_source": document_image},
    )

    content = body.get("result", {}).get("content", [])
    text = content[0]["text"] if content else ""
    assert len(text) > 0
    print(f"\n[MCP OCR result]\n{text}")


def test_mcp_parse_invoice(mcp_client, receipt_image):
    """[MCP → Ollama] ocr_parse_invoice via MCP."""
    headers = _mcp_init(mcp_client)
    body = _mcp_tool_call(
        mcp_client, headers,
        "ocr_parse_invoice",
        {"image_source": receipt_image},
    )

    content = body.get("result", {}).get("content", [])
    text = content[0]["text"] if content else ""
    assert len(text) > 0
    print(f"\n[MCP Invoice result]\n{text}")
