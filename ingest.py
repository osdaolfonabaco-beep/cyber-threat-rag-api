"""
Data Ingestion Module for the Cyber Threat RAG API.

This script is responsible for:
1. Scraping the KrebsOnSecurity homepage to find the latest article.
2. Scraping the content of that article.
3. Processing the text: splitting it into chunks.
4. Embedding the chunks: converting them into vectors using a local model.
5. Storing the vectors and text in a ChromaDB vector store.

This module is designed to be run as a standalone script to populate
or update the vector database with new intelligence.
"""

import logging
import requests
from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import centralized configuration and logger
from config import (
    CHROMA_DB_PATH,
    EMBEDDING_MODEL_NAME,
    logger  # Use the configured logger
)

# --- Module-Specific Constants ---
KREBS_HOMEPAGE_URL = "https://krebsonsecurity.com/"
# Spoof a real browser's User-Agent to avoid 403 Forbidden errors
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36"
}


def fetch_latest_article_text() -> str:
    """
    Fetches the full text of the latest article from KrebsOnSecurity.

    It first scrapes the homepage to find the link to the most recent
    article, then navigates to that article's page to extract its
    full text content.

    Returns:
        str: The full, clean text of the article. Returns an empty
             string if any step in the scraping process fails.
    """
    try:
        # --- Step A: Scrape the homepage ---
        logger.info(f"Scraping homepage to find latest article: {KREBS_HOMEPAGE_URL}")
        response_home = requests.get(
            KREBS_HOMEPAGE_URL, headers=REQUEST_HEADERS, timeout=10
        )
        response_home.raise_for_status()  # Check for HTTP errors
        soup_home = BeautifulSoup(response_home.content, 'html.parser')

        # --- Step B: Find the article link ---
        first_article_header = soup_home.find('h2', class_='entry-title')
        if not first_article_header:
            logger.error("Could not find 'h2.entry-title' on homepage. HTML structure may have changed.")
            return ""
        
        article_link_tag = first_article_header.find('a')
        if not article_link_tag or 'href' not in article_link_tag.attrs:
            logger.error("Found 'h2.entry-title' but no <a> tag with 'href' inside.")
            return ""
        
        article_url = article_link_tag['href']
        logger.info(f"Found latest article URL: {article_url}")

        # --- Step C: Scrape the article page ---
        logger.info(f"Fetching article content from: {article_url}")
        response_article = requests.get(
            article_url, headers=REQUEST_HEADERS, timeout=10
        )
        response_article.raise_for_status()
        soup_article = BeautifulSoup(response_article.content, 'html.parser')

        # --- Step D: Extract the content ---
        entry_div = soup_article.find('div', class_='entry-content')
        if not entry_div:
            logger.error(f"Could not find 'div.entry-content' on article page: {article_url}. HTML may have changed.")
            return ""
        
        paragraphs = entry_div.find_all('p')
        article_text = "\n".join([p.get_text() for p in paragraphs])
        return article_text

    except requests.RequestException as e:
        logger.error(f"A web request failed during scraping: {e}")
        return ""
    except Exception as e:
        logger.error(f"An unexpected error occurred in fetch_latest_article_text: {e}")
        return ""


def process_and_store_text(text: str) -> None:
    """
    Processes raw text and stores it in the vector database.

    The process involves:
    1. Chunking: Splitting the text into small, overlapping chunks.
    2. Embedding: Converting each chunk into a vector using a local model.
    3. Storing: Saving the chunks and their vectors to ChromaDB.

    Args:
        text: The raw article text to process.

    Side Effects:
        Writes data to the ChromaDB directory specified in config.py.
    """
    if not text:
        logger.warning("No text provided to process_and_store_text. Skipping.")
        return

    try:
        # --- 1. Chunking ---
        logger.info("Splitting text into documents (chunks)...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        documents = text_splitter.create_documents([text])
        logger.info(f"Text split into {len(documents)} documents.")

        # --- 2. Embedding ---
        logger.info(f"Initializing local embedding model: {EMBEDDING_MODEL_NAME}")
        # This will download the model from Hugging Face if not cached
        embeddings_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME
        )
        logger.info("Embedding model loaded successfully.")

        # --- 3. Storing ---
        logger.info(f"Creating/updating vector store at: {CHROMA_DB_PATH}")
        # This creates the directory if it doesn't exist
        # and adds the new documents.
        Chroma.from_documents(
            documents=documents,
            embedding=embeddings_model,
            persist_directory=CHROMA_DB_PATH
        )
        
        logger.info("Successfully processed and stored text in ChromaDB!")

    except Exception as e:
        logger.error(f"Failed to process and store text: {e}", exc_info=True)
        # exc_info=True adds the full traceback to the log


def main():
    """
    Main function to run the ingestion process as a standalone script.
    Fetches the latest article and stores it in the database.
    """
    logger.info("--- [START] Data Ingestion Script ---")
    article_text = fetch_latest_article_text()
    
    if article_text:
        logger.info(f"Successfully fetched article text ({len(article_text)} characters).")
        # Log a small preview
        logger.info(f"Article preview: {article_text[:200]}...")
        
        process_and_store_text(article_text)
    else:
        logger.warning("Failed to fetch article text. Ingestion aborted.")
    
    logger.info("--- [END] Data Ingestion Script ---")


if __name__ == "__main__":
    # This block allows the script to be run directly
    # e.g., `python ingest.py`
    main()