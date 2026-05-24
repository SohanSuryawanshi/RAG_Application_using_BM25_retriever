import os
import logging
from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config.config import Config


class VectorStoreManager:
    """
    Manages embedding generation and FAISS vector store operations.
    """

    def __init__(self):

        self.logger = logging.getLogger(self.__class__.__name__)

        # Use centralized config
        self.embedding_model = Config.EMBEDDING_MODEL
        self.vector_db_path = Config.FAISS_INDEX_PATH

        # Initialize embedding model (IMPORTANT FIX)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            encode_kwargs={"normalize_embeddings": True}
        )

    def create_vector_store(self, chunks: List[Document]) -> FAISS:
        """
        Create FAISS vector store from document chunks.
        """

        try:
            if not chunks:
                raise ValueError("No chunks provided for embedding creation.")

            self.logger.info("Creating FAISS vector store...")
            self.logger.info("Total chunks: %s", len(chunks))

            # Ensure directory exists
            os.makedirs(self.vector_db_path, exist_ok=True)

            vectordb = FAISS.from_documents(
                documents=chunks,
                embedding=self.embeddings
            )

            vectordb.save_local(self.vector_db_path)

            self.logger.info(f"Vector store saved at: {self.vector_db_path}")

            return vectordb

        except Exception as e:
            self.logger.error("Error creating FAISS vector store: %s", str(e))
            raise

    def load_vector_store(self) -> FAISS:
        """
        Load existing FAISS vector store.
        """

        try:
            if not os.path.exists(self.vector_db_path):
                raise FileNotFoundError(
                    f"Vector store not found at: {self.vector_db_path}"
                )

            self.logger.info("Loading FAISS vector store...")

            vectordb = FAISS.load_local(
                self.vector_db_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )

            self.logger.info("Vector store loaded successfully.")

            return vectordb

        except Exception as e:
            self.logger.error("Error loading vector store: %s", str(e))
            raise

    def get_retriever(self, k: int = None):
        """
        Create retriever from FAISS vector store.
        """

        try:
            vectordb = self.load_vector_store()

            k = k or Config.TOP_K  # use config

            retriever = vectordb.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )

            self.logger.info(f"Retriever created | top_k={k}")

            return retriever

        except Exception as e:
            self.logger.error("Error creating retriever: %s", str(e))
            raise

    def get_all_documents(self) -> List[Document]:
        """
        Retrieve all documents stored in the FAISS vector store.
        Needed for BM25 (hybrid search).
        """

        try:
            self.logger.info("Fetching all documents from FAISS store...")

            vectordb = self.load_vector_store()

            # FAISS stores docs in docstore._dict
            docs = list(vectordb.docstore._dict.values())

            self.logger.info("Total documents fetched: %s", len(docs))

            return docs

        except Exception as e:
            self.logger.error("Error fetching documents: %s", str(e))
            raise