
import os

from dotenv import load_dotenv
from google import genai

from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings


load_dotenv()


def get_google_client():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing from .env")

    return genai.Client(api_key=api_key)


def get_evaluator_llm():

    model = os.getenv("RAGAS_EVALUATOR_MODEL")

    if not model:
        raise ValueError("RAGAS_EVALUATOR_MODEL is missing from .env")

    client = get_google_client()

    return llm_factory(
        model,
        provider="google",
        client=client,
    )


def get_evaluator_embeddings():

    model = os.getenv(
        "RAGAS_EMBEDDING_MODEL",
        "gemini-embedding-001"
    )

    client = get_google_client()

    return GoogleEmbeddings(
        client=client,
        model=model,
    )
