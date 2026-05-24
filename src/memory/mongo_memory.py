import logging
from langchain_community.chat_message_histories import MongoDBChatMessageHistory
# from langchain_mongodb import MongoDBChatMessageHistory
from config.config import Config


class MongoChatHistoryManager:
    """
    Handles MongoDB chat history storage for RAG chatbots.
    """

    def __init__(self):

        self.logger = logging.getLogger(self.__class__.__name__)

        self.mongo_uri = Config.MONGO_URI
        self.database_name = Config.MONGO_DB_NAME
        self.collection_name = Config.MONGO_COLLECTION_NAME

        if not self.mongo_uri:
            raise ValueError("MONGO_URI is not set in config")

    def get_chat_history(self, session_id: str) -> MongoDBChatMessageHistory:
        """
        Retrieve chat history object for a session.
        """

        if not session_id:
            raise ValueError("session_id is required")

        try:
            self.logger.info(f"Loading chat history | session_id={session_id}")

            history = MongoDBChatMessageHistory(
                connection_string=self.mongo_uri,
                session_id=session_id,
                database_name=self.database_name,
                collection_name=self.collection_name
            )

            return history

        except Exception as e:
            self.logger.error("Failed to load chat history: %s", str(e))
            raise