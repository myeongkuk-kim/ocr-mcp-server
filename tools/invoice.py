from utils.vlm import aquery_vlm, query_vlm

INVOICE_PROMPT = """Analyze this receipt or invoice image and extract structured data.

Return a JSON object with these fields:
- "vendor": supplier/store name
- "date": date of the transaction
- "items": list of items, each with "name", "quantity", "unit_price", "amount"
- "subtotal": subtotal before tax
- "tax": tax amount
- "total": total amount
- "currency": currency code (e.g. "KRW", "USD")
- "notes": any additional info (payment method, address, etc.)

If a field cannot be determined, use null.
Return ONLY valid JSON, no markdown fences or extra text."""


def parse_invoice(image_source: str, model: str | None = None) -> str:
    """Parse a receipt or invoice image into structured data.

    Args:
        image_source: File path or URL of the receipt/invoice image.
        model: Ollama VLM model name (optional, defaults to server default).

    Returns:
        JSON string with keys: vendor, date, items, subtotal, tax, total, currency, notes.
    """
    return query_vlm(image_source, INVOICE_PROMPT, model=model)


async def aparse_invoice(image_source: str, model: str | None = None) -> str:
    """Async version of parse_invoice."""
    return await aquery_vlm(image_source, INVOICE_PROMPT, model=model)
