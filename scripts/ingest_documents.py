import argparse
from src.ingestion import load_chunks
from src.vector_database import upsert_documents


def main():
    parser = argparse.ArgumentParser(description="Ingest university documents into Qdrant.")
    parser.add_argument("--folder", default="data/documents", help="Path to source documents folder")
    parser.add_argument("--reset", action="store_true", help="Recreate the Qdrant collection before uploading")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Ingest using legacy unenriched v3 chunking (for manual baseline comparison)",
    )
    args = parser.parse_args()

    enriched = not args.baseline
    chunks = load_chunks(folder=args.folder, enriched=enriched)
    mode_label = "enriched (Advanced RAG)" if enriched else "raw (Baseline v3)"
    print(f"Prepared {len(chunks)} chunks [{mode_label}] from '{args.folder}'.")
    upsert_documents(chunks, recreate=args.reset)


if __name__ == "__main__":
    main()
