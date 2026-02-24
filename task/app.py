from pathlib import Path

from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


SYSTEM_PROMPT = """You are a RAG-powered assistant for the DW 395 HCG microwave oven manual. Your answers are based only on retrieved context from the manual.

The user message will contain two sections:
1. RAG Context: relevant excerpts from the microwave manual.
2. User Question: the question to answer.

You must:
- Answer only using the information in the RAG Context. If the context does not contain enough information, say so.
- Refuse to answer questions that are not about the microwave manual, not grounded in the RAG Context, or outside the scope of the conversation (e.g. general knowledge, other topics). Politely decline and ask the user to ask about the microwave."""

USER_PROMPT = """RAG Context:
{context}

User Question:
{question}"""


DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "vectordb",
    "user": "postgres",
    "password": "postgres",
}

CHAT_DEPLOYMENT = "gpt-4o"
EMBEDDING_DIMENSIONS = 1536
TOP_K = 5
MIN_SCORE = 0.5


def run_console_chat() -> None:
    embeddings_client = DialEmbeddingsClient(
        deployment_name="text-embedding-3-small-1", api_key=API_KEY
    )
    chat_client = DialChatCompletionClient(
        deployment_name=CHAT_DEPLOYMENT, api_key=API_KEY
    )
    text_processor = TextProcessor(
        embeddings_client=embeddings_client, db_config=DB_CONFIG
    )

    manual_path = Path(__file__).parent / "embeddings" / "microwave_manual.txt"
    text_processor.process_text_file(
        file_path=str(manual_path),
        document_name="microwave_manual",
        chunk_size=300,
        overlap=40,
        dimensions=EMBEDDING_DIMENSIONS,
        truncate_table=True,
    )

    conversation = Conversation()
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        context_texts = text_processor.search(
            mode=SearchMode.COSINE_DISTANCE,
            user_request=user_input,
            top_k=TOP_K,
            min_score=MIN_SCORE,
            dimensions=EMBEDDING_DIMENSIONS,
        )
        context = "\n\n".join(context_texts) if context_texts else "(No relevant context found.)"

        user_message_content = USER_PROMPT.format(
            context=context, question=user_input
        )
        messages = [
            Message(Role.SYSTEM, SYSTEM_PROMPT),
            Message(Role.USER, user_message_content),
        ]
        reply = chat_client.get_completion(messages)
        conversation.add_message(Message(Role.USER, user_input))
        conversation.add_message(reply)
        print(f"Assistant: {reply.content}\n")


if __name__ == "__main__":
    run_console_chat()