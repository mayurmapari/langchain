import re

from langchain_core.documents import Document


def clean_text(text):

    # Normalize line breaks
    text = text.replace("\r\n", "\n")

    # Remove excessive spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_documents(documents):

    cleaned_documents = []

    for doc in documents:

        cleaned_text = clean_text(doc.page_content)

        if not cleaned_text:
            continue

        cleaned_doc = Document(
            page_content=cleaned_text,
            metadata=doc.metadata.copy()
        )

        cleaned_documents.append(cleaned_doc)

    return cleaned_documents