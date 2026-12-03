from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter
)

from langchain_core.documents import Document

from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def recursive_chunking(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    return chunks


def fixed_chunking(documents):

    splitter = CharacterTextSplitter(
        separator=" ",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )

    return splitter.split_documents(documents)


def chunk_documents(documents, strategy="recursive"):

    if strategy == "recursive":

        return recursive_chunking(documents)

    elif strategy == "fixed":

        return fixed_chunking(documents)

    else:

        raise ValueError(
            f"Unsupported chunking strategy: {strategy}"
        )