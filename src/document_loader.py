from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from src.config import DOCUMENT_DIR


def load_documents():

    all_documents = []

    pdf_files = list(DOCUMENT_DIR.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(
            f"No PDF documents found in {DOCUMENT_DIR}"
        )

    for pdf_path in pdf_files:

        print(f"Loading: {pdf_path.name}")

        loader = PyMuPDFLoader(str(pdf_path))

        pages = loader.load()

        for page in pages:

            page.metadata["source"] = pdf_path.name

            page.metadata["document_id"] = pdf_path.stem

            # PyMuPDF page indexing starts from zero
            page.metadata["page_number"] = (
                page.metadata.get("page", 0) + 1
            )

            if page.page_content.strip():
                all_documents.append(page)

    print(f"Total extracted pages: {len(all_documents)}")

    return all_documents