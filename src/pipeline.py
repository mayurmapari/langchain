from src.retrieval import (
    retrieve_documents,
    prepare_context
)

from src.generation import generate_answer


def run_rag(question, retrieval_strategy=None):

    # Step 1: Retrieve relevant chunks
    retrieved_docs = retrieve_documents(
        question,
        strategy=retrieval_strategy
    )

    # Step 2: Construct context
    context = prepare_context(
        retrieved_docs
    )

    # Step 3: Generate answer
    answer = generate_answer(
        question,
        context
    )

    # Step 4: Prepare source references
    sources = []

    for doc in retrieved_docs:

        sources.append({

            "document": doc.metadata.get("source"),

            "page": doc.metadata.get(
                "page_number",
                doc.metadata.get("page", 0) + 1
            ),

            "content": doc.page_content

        })

    return {

        "question": question,

        "answer": answer,

        "sources": sources,

        "retrieved_chunks": len(retrieved_docs)

    }