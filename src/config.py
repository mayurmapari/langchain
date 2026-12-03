import os

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = BASE_DIR / "data" / "documents"

VECTORSTORE_DIR = BASE_DIR / "vectorstore"

EVALUATION_DIR = BASE_DIR / "data" / "evaluation"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-2"
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))

CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", 5))

RETRIEVAL_METHOD = os.getenv(
    "RETRIEVAL_METHOD",
    "similarity"
)

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing from .env")