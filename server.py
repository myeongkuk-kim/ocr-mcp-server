import sys
from pathlib import Path

# Ensure project root is on sys.path for imports
sys.path.insert(0, str(Path(__file__).parent))

import logging

from fastapi import FastAPI
from fastmcp import FastMCP

from tools.ocr import aextract_document_structure
from tools.invoice import aparse_invoice

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ocr-mcp")

mcp = FastMCP("OCR Vision Server")


@mcp.tool()
async def ocr_extract_document_structure(image_source: str, model: str | None = None) -> str:
    """Extract text and structural layout (sections, tables) from a document image.

    Args:
        image_source: File path or URL of the document image.
        model: Ollama VLM model name (optional, defaults to server default).

    Returns:
        JSON string with keys: text, sections, tables, layout.
    """
    logger.info(f"[ocr_extract] image_source={image_source}, model={model}")
    result = await aextract_document_structure(image_source, model=model)
    logger.info(f"[ocr_extract] result={result[:500]}")
    return result


@mcp.tool()
async def ocr_parse_invoice(image_source: str, model: str | None = None) -> str:
    """Parse a receipt or invoice image into structured data.

    Args:
        image_source: File path or URL of the receipt/invoice image.
        model: Ollama VLM model name (optional, defaults to server default).

    Returns:
        JSON string with keys: vendor, date, items, subtotal, tax, total, currency, notes.
    """
    logger.info(f"[ocr_invoice] image_source={image_source}, model={model}")
    result = await aparse_invoice(image_source, model=model)
    logger.info(f"[ocr_invoice] result={result[:500]}")
    return result


# Mount MCP on FastAPI with Streamable HTTP
mcp_app = mcp.http_app(path="/", transport="streamable-http", stateless_http=True)
app = FastAPI(lifespan=mcp_app.router.lifespan_context)
app.mount("/mcp", mcp_app)


@app.get("/health")
async def health():
    return {"status": "ok", "server": "OCR Vision Server"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
