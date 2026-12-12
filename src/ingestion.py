import re
from pathlib import Path
from pypdf import PdfReader
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

SUPPORTED = {".txt", ".md", ".pdf"}


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_metadata(path: Path, text: str) -> dict:
    title = path.stem.replace("_", " ").title()
    category = "General"
    document_id = ""
    effective_date = ""

    for line in text.splitlines()[:15]:
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
        elif stripped.lower().startswith("category:"):
            category = stripped.split(":", 1)[1].strip()
        elif stripped.lower().startswith("document id:"):
            document_id = stripped.split(":", 1)[1].strip()
        elif stripped.lower().startswith("effective date:"):
            effective_date = stripped.split(":", 1)[1].strip()

    return {
        "title": title,
        "category": category,
        "document_id": document_id,
        "effective_date": effective_date,
    }


def _is_metadata_only_section(section_text: str) -> bool:
    """Detect H1 document-header stubs that contain only title/category/ID/date metadata."""
    meaningful_lines = []
    for line in section_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("# "):
            continue
        if re.match(r"^(category|document id|effective date)\s*:", s, flags=re.IGNORECASE):
            continue
        meaningful_lines.append(s)
    return len(meaningful_lines) == 0


def split_by_markdown_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in lines:
        if re.match(r"^#{1,3}\s+", line.strip()):
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = re.sub(r"^#{1,3}\s+", "", line.strip())
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    return [
        (heading, "\n".join(body).strip())
        for heading, body in sections
        if "\n".join(body).strip()
    ]


def chunk_section(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if overlap >= size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            boundary = max(cleaned.rfind("\n\n", start, end), cleaned.rfind(". ", start, end))
            if boundary > start + size // 2:
                end = boundary + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_chunks(folder: str = "data/documents", enriched: bool = True) -> list[dict]:
    """Load and chunk documents.

    When enriched=True (Advanced RAG):
      - Drops metadata-only H1 header stubs so they do not steal Top-K retrieval slots.
      - Injects Document Title, Document ID, Category, and Section into `embedding_text`
        so both dense embeddings and BM25 lexical search have full contextual metadata.
    When enriched=False (Baseline v3):
      - Preserves original raw section chunking behavior for apples-to-apples benchmarking.
    """
    result: list[dict] = []
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Documents folder not found: {root.resolve()}")

    for path in sorted(root.glob("**/*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            text = read_file(path)
            meta = extract_metadata(path, text)
            sections = (
                split_by_markdown_sections(text)
                if path.suffix.lower() == ".md"
                else [("Document", text)]
            )
            chunk_idx = 0
            for section_name, section_text in sections:
                if enriched and _is_metadata_only_section(section_text):
                    continue
                for chunk in chunk_section(section_text):
                    if enriched:
                        header_parts = [f"Document: {meta['title']}"]
                        if meta["document_id"]:
                            header_parts.append(f"Document ID: {meta['document_id']}")
                        header_parts.append(f"Category: {meta['category']}")
                        header_parts.append(f"Section: {section_name}")
                        embedding_text = " | ".join(header_parts) + "\n" + chunk
                    else:
                        embedding_text = chunk

                    result.append({
                        "text": chunk,
                        "embedding_text": embedding_text,
                        "source": path.as_posix(),
                        "filename": path.name,
                        "title": meta["title"],
                        "category": meta["category"],
                        "document_id": meta["document_id"],
                        "effective_date": meta["effective_date"],
                        "section": section_name,
                        "chunk_index": chunk_idx,
                    })
                    chunk_idx += 1
    return result
