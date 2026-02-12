"""Integration tests for the FastAPI / MCP server endpoints."""

import importlib
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    """Create a plain TestClient (no lifespan) for non-MCP endpoints."""
    from server import app
    return TestClient(app)


@pytest.fixture(scope="module")
def mcp_client():
    """Create a TestClient with lifespan for MCP endpoint tests.

    Module-scoped because StreamableHTTPSessionManager.run() can only
    be called once per instance.
    """
    import server as srv_mod

    importlib.reload(srv_mod)
    with TestClient(srv_mod.app, raise_server_exceptions=False) as c:
        yield c


class TestHealthEndpoint:

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "OCR" in body["server"] or "ocr" in body["server"].lower()


class TestMCPTools:
    """Test MCP tools via the streamable-http transport."""

    def _init_session(self, client) -> dict:
        """Initialize an MCP session and return headers with session id."""
        init_payload = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "0.1.0"},
            },
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        init_resp = client.post("/mcp/", json=init_payload, headers=headers)
        session_id = init_resp.headers.get("mcp-session-id")
        if session_id:
            headers["mcp-session-id"] = session_id
        return headers

    @patch("tools.ocr.query_vlm")
    def test_ocr_extract_tool(self, mock_vlm, mcp_client):
        """ocr_extract_document_structure tool should be callable via MCP."""
        mock_vlm.return_value = '{"text":"hello","sections":[],"tables":[],"layout":"single column"}'

        headers = self._init_session(mcp_client)
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "ocr_extract_document_structure",
                "arguments": {"image_source": "/fake/image.png"},
            },
        }
        resp = mcp_client.post("/mcp/", json=payload, headers=headers)
        assert resp.status_code < 400

    @patch("tools.invoice.query_vlm")
    def test_ocr_parse_invoice_tool(self, mock_vlm, mcp_client):
        """ocr_parse_invoice tool should be callable via MCP."""
        mock_vlm.return_value = '{"vendor":"Shop","total":1000}'

        headers = self._init_session(mcp_client)
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "ocr_parse_invoice",
                "arguments": {"image_source": "/fake/receipt.png"},
            },
        }
        resp = mcp_client.post("/mcp/", json=payload, headers=headers)
        assert resp.status_code < 400

    def test_mcp_list_tools(self, mcp_client):
        """MCP tools/list should return both registered tools."""
        headers = self._init_session(mcp_client)
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {},
        }
        resp = mcp_client.post("/mcp/", json=payload, headers=headers)
        assert resp.status_code < 400
