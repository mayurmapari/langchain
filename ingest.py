from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunking import chunk_documents
from src.vector_store import create_vector_store


def main():

    print("Loading PDF documents...")

    documents = load_documents()

    print("Cleaning documents...")

    cleaned_documents = clean_documents(documents)

    print("Creating chunks...")

    chunks = chunk_documents(
        cleaned_documents,
        strategy="recursive"
    )

    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks[:3]):

        print(f"\nChunk {index + 1}")

        print(chunk.page_content[:300])

        print("Metadata:", chunk.metadata)

    print("\nGenerating embeddings...")

    create_vector_store(chunks)

    print("\nIngestion completed successfully!")


if __name__ == "__main__":
    main()