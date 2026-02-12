"""Tests for utils/vlm.py — image loading and VLM query logic."""

import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest


# ---------------------------------------------------------------------------
# _load_image_bytes
# ---------------------------------------------------------------------------

class TestLoadImageBytes:
    """Tests for _load_image_bytes (file path & URL loading)."""

    def test_load_from_local_file(self, tmp_path):
        """Local file path should return file contents as bytes."""
        from utils.vlm import _load_image_bytes

        img = tmp_path / "sample.png"
        img.write_bytes(b"\x89PNG fake image data")

        result = _load_image_bytes(str(img))
        assert result == b"\x89PNG fake image data"

    def test_load_from_local_file_not_found(self):
        """Non-existent file should raise FileNotFoundError."""
        from utils.vlm import _load_image_bytes

        with pytest.raises(FileNotFoundError, match="Image not found"):
            _load_image_bytes("/no/such/file.png")

    @patch("utils.vlm.httpx.get")
    def test_load_from_url(self, mock_get):
        """HTTP(S) URL should fetch via httpx and return content."""
        from utils.vlm import _load_image_bytes

        mock_resp = MagicMock()
        mock_resp.content = b"downloaded image bytes"
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = _load_image_bytes("https://example.com/image.png")

        assert result == b"downloaded image bytes"
        mock_get.assert_called_once_with(
            "https://example.com/image.png", follow_redirects=True, timeout=30
        )
        mock_resp.raise_for_status.assert_called_once()

    @patch("utils.vlm.httpx.get")
    def test_load_from_url_http_error(self, mock_get):
        """HTTP error should propagate."""
        from utils.vlm import _load_image_bytes

        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "404", request=MagicMock(), response=MagicMock()
        )
        mock_get.return_value = mock_resp

        with pytest.raises(httpx.HTTPStatusError):
            _load_image_bytes("https://example.com/missing.png")


# ---------------------------------------------------------------------------
# query_vlm
# ---------------------------------------------------------------------------

class TestQueryVlm:
    """Tests for query_vlm — Ollama VLM interaction."""

    @patch("utils.vlm._client")
    def test_query_vlm_returns_model_response(self, mock_client, tmp_path):
        """query_vlm should send base64 image to Ollama and return text."""
        from utils.vlm import query_vlm

        img = tmp_path / "doc.png"
        img.write_bytes(b"fake png")

        mock_msg = MagicMock()
        mock_msg.message.content = '{"text": "hello"}'
        mock_client.chat.return_value = mock_msg

        result = query_vlm(str(img), "extract text")

        assert result == '{"text": "hello"}'
        call_args = mock_client.chat.call_args
        assert call_args.kwargs["model"] == "moondream"  # default
        msg = call_args.kwargs["messages"][0]
        assert msg["content"] == "extract text"
        assert msg["images"][0] == base64.b64encode(b"fake png").decode()

    @patch("utils.vlm._client")
    def test_query_vlm_custom_model(self, mock_client, tmp_path):
        """Custom model name should be forwarded to Ollama."""
        from utils.vlm import query_vlm

        img = tmp_path / "doc.png"
        img.write_bytes(b"img")

        mock_msg = MagicMock()
        mock_msg.message.content = "ok"
        mock_client.chat.return_value = mock_msg

        query_vlm(str(img), "prompt", model="llava")

        assert mock_client.chat.call_args.kwargs["model"] == "llava"
