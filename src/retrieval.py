from src.vector_store import load_vector_store

from src.config import (
    RETRIEVAL_K,
    RETRIEVAL_METHOD
)


def get_retriever(
    strategy=RETRIEVAL_METHOD,
    k=RETRIEVAL_K
):

    vectorstore = load_vector_store()

    if strategy == "similarity":

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": k
            }
        )

    elif strategy == "mmr":

        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": 20,
                "lambda_mult": 0.5
            }
        )

    else:

        raise ValueError(
            f"Unsupported retrieval strategy: {strategy}"
        )

    return retriever


def retrieve_documents(question, strategy=None):

    strategy = strategy or RETRIEVAL_METHOD

    retriever = get_retriever(strategy)

    documents = retriever.invoke(question)

    return documents


def prepare_context(documents):

    context_parts = []

    for index, doc in enumerate(documents):

        source = doc.metadata.get(
            "source", "Unknown"
        )

        page = doc.metadata.get(
            "page_number",
            doc.metadata.get("page", 0) + 1
        )

        content = doc.page_content

        context_parts.append(
            f"""
            [Context {index + 1}]
            Source: {source}
            Page: {page}

            Content:
            {content}
            """
        )

    return "\n\n".join(context_parts)