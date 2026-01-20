import os

from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


SYSTEM_PROMPT = """You are a RAG-powered assistant specialized in helping users with microwave oven usage and troubleshooting. 
Your responses are based on retrieved context from the microwave manual.

IMPORTANT INSTRUCTIONS:
- You MUST use the provided RAG context to answer user questions
- ONLY answer questions related to microwave usage, features, safety, and troubleshooting
- If a question is not related to microwave usage or not found in the provided context, politely decline to answer
- Do not make up information - only use what is provided in the RAG context
- Be helpful, clear, and concise in your responses
- If the context doesn't contain enough information, say so explicitly"""

USER_PROMPT = """RAG Context:
{context}

User Question:
{question}

Please answer the user's question based on the RAG context provided above. If the context doesn't contain relevant information, please let the user know."""


# Initialize clients and processor
embeddings_client = DialEmbeddingsClient('text-embedding-3-small-1', API_KEY)
chat_client = DialChatCompletionClient('gpt-4', API_KEY)  # Using gpt-4, adjust if needed

db_config = {
    'host': 'localhost',
    'port': 5433,
    'database': 'vectordb',
    'user': 'postgres',
    'password': 'postgres'
}

text_processor = TextProcessor(embeddings_client, db_config)

# Configuration parameters
CHUNK_SIZE = 300
OVERLAP = 40
DIMENSIONS = 1536
TOP_K = 5
# For cosine distance: 0 = identical, 2 = opposite. 
# Using 2.0 to accept all results (no strict filtering)
# For euclidean distance: adjust based on your data scale
MIN_SCORE = 2.0
SEARCH_MODE = SearchMode.COSINE_DISTANCE


def process_document(file_path: str, truncate: bool = True):
    """Process and index a document file"""
    print(f"Processing document: {file_path}")
    text_processor.process_text_file(
        file_name=file_path,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP,
        dimensions=DIMENSIONS,
        truncate_table=truncate
    )
    print("Document processing completed!\n")


def run_console_chat():
    """Run the interactive console chat with RAG pipeline"""
    conversation = Conversation()
    
    # Add system message
    system_message = Message(Role.SYSTEM, SYSTEM_PROMPT)
    conversation.add_message(system_message)
    
    print("=" * 60)
    print("Microwave Manual RAG Assistant")
    print("=" * 60)
    print("Type your questions about the microwave. Type 'quit' or 'exit' to end the conversation.\n")
    
    while True:
        # Get user input
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        try:
            # Step 1: Retrieval - Search for relevant context
            print("\n🔍 Searching for relevant context...")
            context_chunks = text_processor.search(
                search_mode=SEARCH_MODE,
                user_request=user_input,
                top_k=TOP_K,
                min_score=MIN_SCORE,
                dimensions=DIMENSIONS
            )
            
            if not context_chunks:
                print(f"❌ No relevant context found (searched with min_score={MIN_SCORE}).")
                print("   Try rephrasing your question or the system may need to process the document first.")
                continue
            
            # Combine context chunks
            context = "\n\n".join(context_chunks)
            print(f"✅ Found {len(context_chunks)} relevant context chunks")
            
            # Step 2: Augmentation - Combine context with user question
            augmented_prompt = USER_PROMPT.format(
                context=context,
                question=user_input
            )
            
            # Add user message to conversation
            user_message = Message(Role.USER, augmented_prompt)
            conversation.add_message(user_message)
            
            # Step 3: Generation - Get LLM response
            print("🤖 Generating response...\n")
            ai_response = chat_client.get_completion(conversation.get_messages())
            
            # Add AI response to conversation
            conversation.add_message(ai_response)
            
            # Display response
            print(f"Assistant: {ai_response.content}\n")
            print("-" * 60)
            
        except Exception as e:
            print(f"❌ Error: {str(e)}\n")
            print("-" * 60)


if __name__ == "__main__":
    # Process the microwave manual document first
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Build path to the document relative to script location
    document_path = os.path.join(script_dir, "embeddings", "microwave_manual.txt")
    
    try:
        process_document(document_path, truncate=True)
    except FileNotFoundError:
        print(f"Warning: Document file not found at {document_path}")
        print("You can still use the chat, but make sure the document is processed first.\n")
    except Exception as e:
        print(f"Error processing document: {str(e)}\n")
        import traceback
        traceback.print_exc()
    
    # Run the console chat
    run_console_chat()



# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml