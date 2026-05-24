import logging
import uuid
import gradio as gr

from langchain_core.messages import AIMessage

from src.chains.rag_chain import RagChainBuilder
from src.memory.mongo_memory import MongoChatHistoryManager


class ChatbotUI:

    def __init__(self):

        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize RAG chain
        rag_builder = RagChainBuilder()
        self.rag_chain = rag_builder.build_chain()

        # Mongo history manager
        self.mongo_manager = MongoChatHistoryManager()

        # Session ID
        self.session_id = str(uuid.uuid4())

    def chat(self, user_message, history):

        # ✅ Extract string from Gradio 4.x message dict if needed
        if isinstance(user_message, dict):
            user_message = user_message.get("text") or user_message.get("content") or str(user_message)

        user_message = str(user_message).strip()

        if not user_message:
            return history or []

        if history is None:
            history = []

        # Normalize history to dict format
        normalized = []
        for h in history:
            if isinstance(h, dict) and "role" in h and "content" in h:
                normalized.append(h)
            elif isinstance(h, (list, tuple)) and len(h) == 2:
                u, a = h
                if u:
                    normalized.append({"role": "user", "content": str(u)})
                if a:
                    normalized.append({"role": "assistant", "content": str(a)})
        history = normalized

        try:
            result = self.rag_chain.invoke(
                {"question": user_message},  # ✅ Now guaranteed to be a plain string
                config={"configurable": {"session_id": self.session_id}}
            )

            if isinstance(result, str):
                answer = result
            elif isinstance(result, dict):
                answer = result.get("answer") or result.get("content") or str(result)
            elif isinstance(result, AIMessage):
                answer = result.content
            else:
                answer = str(result)

            answer = str(answer)

        except Exception as e:
            self.logger.error("Chat error: %s", str(e))
            answer = "Model error. Please check configuration."

        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": answer})

        return history

    def clear_chat(self):
        try:
            mongo_history = self.mongo_manager.get_chat_history(self.session_id)
            mongo_history.clear()
        except Exception as e:
            self.logger.error("Error clearing history: %s", str(e))

        return []

    def launch(self):
        gradio_version = tuple(int(x) for x in gr.__version__.split(".")[:2])

        with gr.Blocks(title="RAG Chatbot") as demo:
            gr.Markdown("# 📚 Chatbot using RAG")

            # if gradio_version >= (4, 0):
            #     chatbot = gr.Chatbot(type="messages")
            # else:
            chatbot = gr.Chatbot()

            msg = gr.Textbox(placeholder="Ask a question about your documents...")
            clear = gr.Button("Clear Chat")

            msg.submit(self.chat, [msg, chatbot], chatbot)
            clear.click(self.clear_chat, None, chatbot, queue=False)

        demo.launch()