import logging
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.config import Config


class DocumentChunker:
    """
    Handles document chunking for RAG pipelines.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: List[str] | None = None
    ):
        """
        Initialize the chunker.
        """

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

        self.logger = logging.getLogger(self.__class__.__name__)

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.
        """

        try:
            if not documents:
                self.logger.warning("No documents provided for chunking.")
                return []

            self.logger.info(
                "Chunking started | docs=%s | chunk_size=%s | overlap=%s",
                len(documents),
                self.chunk_size,
                self.chunk_overlap
            )

            chunks = self.text_splitter.split_documents(documents)

            # Add chunk-level metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata = chunk.metadata or {}
                chunk.metadata["chunk_id"] = i

            self.logger.info("Chunking completed | total_chunks=%s", len(chunks))

            return chunks

        except Exception as e:
            self.logger.error("Error during chunking: %s", str(e))
            raise

    def chunk_text(self, text: str) -> List[str]:
        """
        Split raw text into chunks.
        """

        try:
            if not text:
                self.logger.warning("Empty text provided.")
                return []

            chunks = self.text_splitter.split_text(text)

            self.logger.info("Text chunking completed | total_chunks=%s", len(chunks))

            return chunks

        except Exception as e:
            self.logger.error("Error during text chunking: %s", str(e))
            raise