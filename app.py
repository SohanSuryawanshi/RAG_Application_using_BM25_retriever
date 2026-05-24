import logging
import sys

from config.config import Config
from src.ui.chatbot_ui import ChatbotUI

import warnings
from langchain._api import LangChainDeprecationWarning

warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)


def main():
    """
    Entry point of the RAG chatbot application.
    """

    # ✅ Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    logger = logging.getLogger("RAG-App")

    try:
        logger.info("🚀 Starting RAG Chatbot Application...")

        # ✅ Validate config early (fail fast)
        Config.validate()

        # Initialize UI
        chatbot = ChatbotUI()

        logger.info("✅ Initialization complete. Launching UI...")

        chatbot.launch()

    except Exception as e:
        logger.error("❌ Application failed to start: %s", str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()