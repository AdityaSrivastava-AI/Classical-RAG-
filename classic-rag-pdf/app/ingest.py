import fitz  # PyMuPDF
from pathlib import Path

from sentence_transformers import SentenceTransformer
import numpy as np
from app.rag import VectorStore



def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts text from a PDF file using PyMuPDF
    """
    doc = fitz.open(pdf_path)
    text = []

    for page in doc:
        text.append(page.get_text())

    doc.close()
    return "\n".join(text)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
):
    """
    Splits text into overlapping chunks
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks


if __name__ == "__main__":
    pdf_dir = Path("data/pdfs")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    vector_store = VectorStore(dim=384)

    for pdf_file in pdf_dir.glob("*.pdf"):
        print(f"\n📄 Processing: {pdf_file.name}")

        text = extract_text_from_pdf(str(pdf_file))
        chunks = chunk_text(text)

        embeddings = model.encode(
            chunks,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        vector_store.add(embeddings, chunks)

    vector_store.save("vectorstore")
    print("\n✅ Vector store saved successfully")

