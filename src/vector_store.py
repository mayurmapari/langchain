import time

from langchain_community.vectorstores import FAISS

from src.embedding import get_embedding_model

from src.config import VECTORSTORE_DIR


def create_vector_store(chunks):

    embedding_model = get_embedding_model()
    batch_size = 100
    batch_delay_seconds = 61
    text_embedding_pairs = []
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for batch_index, start in enumerate(
        range(0, len(chunks), batch_size),
        start=1
    ):
        batch = chunks[start:start + batch_size]
        texts = [chunk.page_content for chunk in batch]

        print(
            f"Embedding batch {batch_index}/{total_batches} "
            f"({len(batch)} chunks)..."
        )

        vectors = embedding_model.embed_documents(
            texts,
            batch_size=batch_size
        )

        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} embeddings, received {len(vectors)}."
            )

        text_embedding_pairs.extend(zip(texts, vectors))

        if batch_index < total_batches:
            print(
                f"Waiting {batch_delay_seconds} seconds to respect "
                "the embedding rate limit..."
            )
            time.sleep(batch_delay_seconds)

    vectorstore = FAISS.from_embeddings(
        text_embeddings=text_embedding_pairs,
        embedding=embedding_model,
        metadatas=[chunk.metadata for chunk in chunks]
    )

    VECTORSTORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vectorstore.save_local(
        str(VECTORSTORE_DIR)
    )

    print("FAISS vector database created!")

    return vectorstore


def load_vector_store():

    embeddings = get_embedding_model()

    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. Run ingestion first."
        )

    vectorstore = FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore