"""End-to-end tests — real Ollama calls (3 total).

Requirements:
  - Ollama running at localhost:11434
  - moondream model pulled (`ollama pull moondream`)

Run:  python -m pytest tests/test_e2e.py -v -s
"""

import json

import httpx
import ollama
import pytest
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


@pytest.fixture(autouse=True)
def _fresh_ollama_client():
    """Reset the Ollama client before each test to avoid stale connections."""
    import utils.vlm as vlm_mod
    vlm_mod._client = ollama.Client(host=vlm_mod.OLLAMA_HOST)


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


def test_ocr_extract_document(document_image):
    """[1/3] extract_document_structure."""
    from tools.ocr import extract_document_structure

    result = extract_document_structure(document_image)
    assert isinstance(result, str) and len(result) > 0
    print(f"\n[OCR result]\n{result}")


def test_parse_invoice(receipt_image):
    """[2/3] parse_invoice."""
    from tools.invoice import parse_invoice

    result = parse_invoice(receipt_image)
    assert isinstance(result, str) and len(result) > 0
    print(f"\n[Invoice result]\n{result}")


def test_query_vlm_direct(document_image):
    """[3/3] query_vlm low-level call."""
    from utils.vlm import query_vlm

    result = query_vlm(document_image, "What text do you see in this image?")
    assert isinstance(result, str) and len(result) > 0
    print(f"\n[VLM description]\n{result}")
