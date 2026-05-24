import logging
from config.config import Config
from ingestion.create_embeddings import VectorStoreManager


class RetrieverPipeline:
    """
    High-level retriever pipeline wrapper.
    """

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.vector_manager = VectorStoreManager()

    def get_retriever(self):
        """
        Get configured retriever.
        """

        try:
            self.logger.info("Initializing retriever pipeline...")

            retriever = self.vector_manager.get_retriever(
                k=Config.TOP_K
            )

            self.logger.info("Retriever ready")

            return retriever

        except Exception as e:
            self.logger.error("Retriever pipeline failed: %s", str(e))
            raise