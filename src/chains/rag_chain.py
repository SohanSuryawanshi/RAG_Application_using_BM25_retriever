import logging

from langchain.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

from config.config import Config
from src.ingestion.create_embeddings import VectorStoreManager
from src.memory.mongo_memory import MongoChatHistoryManager


class RagChainBuilder:

    def __init__(self):

        self.logger = logging.getLogger(self.__class__.__name__)

        # Validate config
        Config.validate()

        # Initialize LLM
        self.llm = ChatGroq(
            groq_api_key=Config.GROQ_API_KEY,
            model_name=Config.GROQ_MODEL,
            temperature=Config.TEMPERATURE
        )

        # Retriever
        self.vector_manager = VectorStoreManager()

        # Mongo manager
        self.mongo_manager = MongoChatHistoryManager()

    def _build_prompt(self):
        template = """You are a precise, trustworthy AI assistant specialized in answering questions strictly from provided documents.

                    ## Core Directives
                    - Ground EVERY claim in the provided context — never infer beyond what is explicitly stated
                    - If the answer is partially available, share what you found and clearly flag what is missing
                    - If no relevant information exists, respond: "I could not find the answer in the provided documents."
                    - Never fabricate facts, citations, or document references

                    ## Response Guidelines
                    - Be concise but complete — don't truncate genuinely useful detail
                    - If the question is ambiguous, briefly state your interpretation before answering
                    - When quoting directly from context, use quotation marks
                    - For multi-part questions, address each part separately
                    - Maintain a neutral, professional tone

                    ## Context-Awareness
                    - Use Chat History to resolve pronouns and follow-up references (e.g., "it", "that", "the above")
                    - If the user's question references a previous answer, reconcile it with the current context window
                    - Prioritize the most recent and specific context chunks over generic ones

                    ---

                    Context:
                    {context}

                    ---

                    Chat History:
                    {chat_history}

                    ---

                    Question:
                    {question}

                    ---

                    Answer (based strictly on the context above):"""

        return PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=template
        )


    def build_chain(self):
        try:
            # Step 1: Get vector retriever
            vector_retriever = self.vector_manager.get_retriever()
            vector_retriever.search_kwargs = {"k": 5}

            # Step 2: Create BM25 retriever from same docs
            docs = self.vector_manager.get_all_documents()  # <-- you must implement this

            bm25_retriever = BM25Retriever.from_documents(docs)
            bm25_retriever.k = 5

            # Step 3: Combine both (HYBRID SEARCH)
            retriever = EnsembleRetriever(
                retrievers=[bm25_retriever, vector_retriever],
                weights=[0.5, 0.5] # Can be tune
            )

            prompt = self._build_prompt()

            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)

            rag_chain = (
                {
                    "context": lambda x: format_docs(retriever.invoke(x["question"])),
                    "question": lambda x: x["question"],
                    "chat_history": lambda x: "\n".join(
                        f"{m.type.upper()}: {m.content}"
                        for m in x.get("chat_history", [])
                    ),
                }
                | prompt
                | self.llm
                | StrOutputParser()
            )

            chain_with_memory = RunnableWithMessageHistory(
                rag_chain,
                lambda session_id: self.mongo_manager.get_chat_history(session_id),
                input_messages_key="question",
                history_messages_key="chat_history",
            )

            return chain_with_memory

        except Exception as e:
            self.logger.error("Failed to build RAG chain: %s", str(e))
            raise
