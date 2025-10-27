"""
Core RAG (Retrieval-Augmented Generation) Logic Module.

This module contains the "brain" of the application. It initializes
all the necessary components for the RAG chain:
1. The LLM (Anthropic Claude 3 Haiku)
2. The Embedding Model (local Hugging Face model)
3. The Vector Store (ChromaDB)
4. The RAG Prompt Template

It exposes a single function, `get_rag_response()`, which the API
layer (main.py) calls to get answers.
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, Runnable
from langchain_core.output_parsers import StrOutputParser
from typing import Dict, Any

# Import centralized config and logger
from config import (
    ANTHROPIC_API_KEY,
    CHROMA_DB_PATH,
    EMBEDDING_MODEL_NAME,
    ANTHROPIC_MODEL_NAME,
    logger  # Use the pre-configured logger
)

# --- RAG Prompt Template ---
# This is the "system prompt" for the RAG chain.
# It strictly instructs the LLM on its role and constraints.
RAG_PROMPT_TEMPLATE = """
You are an expert cybersecurity threat intelligence analyst.
Your sole purpose is to answer the user's question based *ONLY*
on the provided context.

- Do not use any outside knowledge.
- If the context does not contain the answer, you MUST state:
  'Based on the provided context, I do not have that information.'

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

# --- Global Initialization ---
# We initialize the chain components once when the module is imported.
# This ensures the API is ready to serve requests immediately.
# We wrap this in a try/except block to fail fast on startup if
# a critical component (like the DB) is missing.

try:
    # 1. Initialize LLM (The "Brain")
    logger.info(f"Initializing LLM: {ANTHROPIC_MODEL_NAME}")
    llm = ChatAnthropic(
        model=ANTHROPIC_MODEL_NAME,
        temperature=0,  # Strict, factual responses
        api_key=ANTHROPIC_API_KEY
    )

    # 2. Initialize Embedding Model (The "Translator")
    logger.info(f"Initializing embedding model: {EMBEDDING_MODEL_NAME}")
    embeddings_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )

    # 3. Load Vector Store (The "Memory")
    logger.info(f"Loading persistent vector store from: {CHROMA_DB_PATH}")
    vector_store = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings_model
    )

    # 4. Create Retriever
    logger.info("Defining vector store retriever (k=3)...")
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
    )

    # 5. Create RAG Prompt
    logger.info("Creating RAG prompt template...")
    rag_prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # 6. Assemble the RAG Chain
    logger.info("Assembling RAG chain...")
    # This is the "LangChain Expression Language" (LCEL) chain
    # It defines the data flow:
    # 1. Pass the question to the retriever and as passthrough.
    # 2. Format the prompt with retrieved context and the question.
    # 3. Pass the formatted prompt to the LLM.
    # 4. Parse the output to a simple string.
    rag_chain: Runnable[Dict[str, Any], str] = (
        {"context": retriever, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    logger.info("RAG chain created successfully. Core module is ready.")

except FileNotFoundError:
    logger.error(f"FATAL: ChromaDB directory not found at {CHROMA_DB_PATH}.")
    logger.error("Please run the 'ingest.py' script first to create the database.")
    # Re-raise the error to stop the application from starting
    raise
except Exception as e:
    logger.error(f"FATAL: Failed to initialize RAG chain: {e}", exc_info=True)
    # Re-raise the error
    raise


def get_rag_response(question: str) -> str:
    """
    Executes the full RAG chain with a given question.

    This function is intended to be called by the API layer.
    It includes error handling in case the chain invocation fails.

    Args:
        question: The user's question.

    Returns:
        The LLM's answer, based on the retrieved context, or
        an error message if the invocation fails.
    """
    logger.info(f"Invoking RAG chain for question: '{question[:50]}...'")
    try:
        response = rag_chain.invoke(question)
        logger.info("RAG chain invocation successful.")
        return response
    except Exception as e:
        logger.error(f"Error during RAG chain invocation: {e}", exc_info=True)
        # Return a user-friendly error to the API
        return "An error occurred while processing your request. Please check the server logs."


if __name__ == "__main__":
    """
    Main block for direct testing of the core module.
    e.g., `python core.py`
    """
    logger.info("--- [START] Core RAG Module Test ---")
    
    test_question = "What is Cryptomus and why was it fined?"
    
    answer = get_rag_response(test_question)
    
    logger.info(f"\n--- Test Question ---\n{test_question}")
    logger.info(f"\n--- Test Answer ---\n{answer}")
    logger.info("--- [END] Core RAG Module Test ---")