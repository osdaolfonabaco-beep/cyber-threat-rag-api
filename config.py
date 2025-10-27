"""
Configuration Loader for the Cyber Threat RAG API.

This module centralizes all application configuration. It loads sensitive
API keys from a .env file and defines application-wide constants,
such as model names and database paths.

It also configures the root logger for the application.
"""

import os
import logging
from dotenv import load_dotenv
from typing import Optional

# --- Configure Root Logger ---
# Use logging instead of print() for production-ready code.
# This basicConfig will apply to all modules that import this config.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# --- Load Environment Variables ---
# find_dotenv() will automatically locate the .env file.
load_dotenv()

# --- API Key Configuration ---
# Use type hinting (Optional[str]) for clarity.
ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")

# --- Security Validation ---
# Fail fast if critical keys are missing.
# Raising an EnvironmentError is more robust than print() or exit().
if not ANTHROPIC_API_KEY:
    logger.error("FATAL: ANTHROPIC_API_KEY not found in environment.")
    logger.error("Please create a .env file and add ANTHROPIC_API_KEY.")
    raise EnvironmentError(
        "Missing ANTHROPIC_API_KEY. Application cannot start."
    )

# --- Application Constants (Centralized) ---

# Vector Store Configuration
CHROMA_DB_PATH: str = "./chroma_db"

# Embedding Model Configuration
# Using a fast, lightweight, and high-performing open-source model.
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"

# LLM Model Configuration
# Using Haiku for its speed, cost-effectiveness, and capability.
ANTHROPIC_MODEL_NAME: str = "claude-3-haiku-20240307"

logger.info("Configuration loaded successfully. API key found.")