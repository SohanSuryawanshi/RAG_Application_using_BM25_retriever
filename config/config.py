import os
from dotenv import load_dotenv

# Load environment variables once
load_dotenv()


class Config:
    """
    Central configuration class for the RAG chatbot.
    """


    # Groq LLM Configuration
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    TEMPERATURE = max(0.0, min(1.0, float(os.getenv("TEMPERATURE", 0))))


    # Embedding Configuration (IMPORTANT)
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )


    # MongoDB Configuration
    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "rag_chatbot")
    MONGO_COLLECTION_NAME = os.getenv("MONGO_COLLECTION_NAME", "chat_history")

    # FAISS Configuration
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    FAISS_INDEX_PATH = os.path.join(BASE_DIR, "vector_store", "faiss_index")

    # Retriever Configuration
    TOP_K = max(1, int(os.getenv("TOP_K", 3)))
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 100

    # Validation (Fail Fast)
    @classmethod
    def validate(cls):
        if not cls.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set in .env")
