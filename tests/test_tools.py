"""Tests for tools/ocr.py and tools/invoice.py."""

import json
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# extract_document_structure
# ---------------------------------------------------------------------------

class TestExtractDocumentStructure:

    @patch("tools.ocr.query_vlm")
    def test_returns_vlm_response(self, mock_vlm):
        """Should forward image_source to query_vlm with document prompt."""
        from tools.ocr import extract_document_structure

        expected = json.dumps({
            "text": "Sample document text",
            "sections": [{"heading": "Title", "content": "Body"}],
            "tables": [],
            "layout": "single column",
        })
        mock_vlm.return_value = expected

        result = extract_document_structure("/path/to/doc.png")

        assert result == expected
        mock_vlm.assert_called_once()
        args, kwargs = mock_vlm.call_args
        assert args[0] == "/path/to/doc.png"
        assert "structure" in args[1].lower()
        assert kwargs.get("model") is None

    @patch("tools.ocr.query_vlm")
    def test_passes_custom_model(self, mock_vlm):
        """Custom model parameter should be forwarded."""
        from tools.ocr import extract_document_structure

        mock_vlm.return_value = "{}"
        extract_document_structure("/img.png", model="llava")

        assert mock_vlm.call_args.kwargs["model"] == "llava"


# ---------------------------------------------------------------------------
# parse_invoice
# ---------------------------------------------------------------------------

class TestParseInvoice:

    @patch("tools.invoice.query_vlm")
    def test_returns_vlm_response(self, mock_vlm):
        """Should forward image_source to query_vlm with invoice prompt."""
        from tools.invoice import parse_invoice

        expected = json.dumps({
            "vendor": "CoffeeShop",
            "date": "2025-01-15",
            "items": [{"name": "Latte", "quantity": 1, "unit_price": 5000, "amount": 5000}],
            "subtotal": 5000,
            "tax": 500,
            "total": 5500,
            "currency": "KRW",
            "notes": None,
        })
        mock_vlm.return_value = expected

        result = parse_invoice("/receipt.jpg")

        assert result == expected
        args, kwargs = mock_vlm.call_args
        assert args[0] == "/receipt.jpg"
        assert "invoice" in args[1].lower() or "receipt" in args[1].lower()

    @patch("tools.invoice.query_vlm")
    def test_passes_custom_model(self, mock_vlm):
        from tools.invoice import parse_invoice

        mock_vlm.return_value = "{}"
        parse_invoice("/img.png", model="granite")

        assert mock_vlm.call_args.kwargs["model"] == "granite"
