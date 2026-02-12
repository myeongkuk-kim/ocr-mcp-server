from utils.vlm import aquery_vlm, query_vlm

DOCUMENT_STRUCTURE_PROMPT = """Analyze this document image and extract its structure.

Return a JSON object with these fields:
- "text": the full extracted text content
- "sections": list of section objects, each with "heading" and "content"
- "tables": list of tables found, each as a list of rows (each row is a list of cell values)
- "layout": brief description of the document layout (e.g. "single column", "two columns", "form")

If a field has no content, use an empty list or empty string.
Return ONLY valid JSON, no markdown fences or extra text."""


def extract_document_structure(image_source: str, model: str | None = None) -> str:
    """Extract text and structural layout (sections, tables) from a document image.

    Args:
        image_source: File path or URL of the document image.
        model: Ollama VLM model name (optional, defaults to server default).

    Returns:
        JSON string with keys: text, sections, tables, layout.
    """
    return query_vlm(image_source, DOCUMENT_STRUCTURE_PROMPT, model=model)


async def aextract_document_structure(image_source: str, model: str | None = None) -> str:
    """Async version of extract_document_structure."""
    return await aquery_vlm(image_source, DOCUMENT_STRUCTURE_PROMPT, model=model)
