"""
Main API Module for the Cyber Threat RAG API.

This file defines the FastAPI application, its endpoints, and the
Pydantic models for data validation. It serves as the main entry
point for the web server (via uvicorn).

Endpoints:
    - GET /health: Simple health check for monitoring.
    - POST /ask:    The main RAG query endpoint.
"""

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Import the core logic and the configured logger
from core import get_rag_response
from config import logger

# 1. Initialize FastAPI App
# Define metadata for the OpenAPI documentation
app = FastAPI(
    title="Cyber Threat Intel RAG API",
    description="An API for querying a cyber threat intelligence database using RAG, Anthropic Haiku, and ChromaDB.",
    version="1.0.0"
)

# 2. Define Pydantic Models for API Data Validation
# This ensures all incoming and outgoing data matches a strict schema.

class QueryRequest(BaseModel):
    """Pydantic model for an incoming API query."""
    question: str

class QueryResponse(BaseModel):
    """Pydantic model for an outgoing API response."""
    answer: str

# 3. Define API Endpoints

@app.get("/health", tags=["Monitoring"])
async def health_check():
    """
    Simple health check endpoint.
    Used by monitoring systems (like Kubernetes, load balancers)
    to verify that the API is alive and responsive.
    """
    logger.info("Health check endpoint was pinged.")
    return {"status": "ok"}


@app.post("/ask", response_model=QueryResponse, tags=["RAG"])
async def ask_rag_assistant(request: QueryRequest):
    """
    Receives a user question, passes it to the RAG core,
    and returns the context-based answer.
    """
    try:
        logger.info(f"Received new query for /ask: '{request.question[:50]}...'")
        
        # 4. Call the "Brain"
        # This function is now robust and has its own error handling
        response_text = get_rag_response(request.question)
        
        # 5. Handle potential internal errors from the core
        if "An error occurred" in response_text:
            # If the core logic failed, log it as an error here
            # and return a 500 Internal Server Error to the client.
            logger.error(f"Internal error from RAG core: {response_text}")
            raise HTTPException(
                status_code=500,
                detail="An internal server error occurred while processing the request."
            )
        
        # 6. Return the successful response
        logger.info("Successfully generated RAG response.")
        return QueryResponse(answer=response_text)

    except Exception as e:
        # Catch any other unexpected errors in the API layer itself
        logger.error(f"Unexpected error in /ask endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected API error occurred: {e}"
        )

# 7. Entry point for direct execution (e.g., `python main.py`)
if __name__ == "__main__":
    """
    Allows the server to be run directly using `python main.py`
    for development and testing.
    """
    logger.info("Starting Uvicorn server directly (for development)...")
    uvicorn.run(
        "main:app",         # The 'app' object in the 'main.py' file
        host="0.0.0.0",     # Listen on all network interfaces
        port=8000,          # Standard development port
        reload=True         # Automatically restart on code changes
    )

    