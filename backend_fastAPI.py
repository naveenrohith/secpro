
# Fix OpenMP library conflict warning


import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
import shutil
import tempfile
import uuid
import time
import hashlib
import json
import base64
import pandas as pd
import socket
import psutil
import gc
import logging
import threading
import mimetypes
import uvicorn
import datetime
import html
import re
import math
import requests
from collections import OrderedDict
from pathlib import Path

# Add project root to Python path for absolute imports
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 🆕 Image retrieval import
from src.vectorDB.image_manager import ImageManager
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List, Dict, Any, Tuple, Sequence
from pydantic import BaseModel
import asyncio
from nemoguardrails import LLMRails, RailsConfig
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.document_loaders import (
    PyPDFLoader, 
    CSVLoader,
    TextLoader,
    Docx2txtLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.retrievers import EnsembleRetriever
from functools import lru_cache
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from scipy.spatial import distance

from src.utils.agents.agent import GraphvizTool, MermaidTool
from src.database import databaseFunctionality as dbf
# Import the modules for manual test case functionality
from src.utils.tools.context import contextTool as contextTool
from src.utils.tools.manualTest import manualTestCase as manualTestCase

# 🆕 Import ProjectManager for multi-project support
from src.utils.project_manager import ProjectManager, ProjectConfig

from src.guardrails.rag_backend import (
    REFUSAL as GUARDRAILS_REFUSAL,
    consume_action_payload,
    register_list_documents_handler,
    register_rag_handler,
    store_action_payload,
)

# Configure structured logging with proper Unicode support
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('firegpt_backend.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# Set the stream handler encoding to handle Unicode characters
import sys
for handler in logging.getLogger().handlers:
    if isinstance(handler, logging.StreamHandler):
        if hasattr(handler.stream, 'reconfigure'):
            handler.stream.reconfigure(encoding='utf-8', errors='replace')
        elif hasattr(handler, 'setStream'):
            # For older Python versions, wrap the stream
            import io
            handler.setStream(io.TextIOWrapper(
                handler.stream.buffer if hasattr(handler.stream, 'buffer') else sys.stderr.buffer,
                encoding='utf-8',
                errors='replace'
            ))
logger = logging.getLogger(__name__)

# Global NeMo guardrails instance
nemo_rails: Optional[LLMRails] = None

# 🆕 Thread-local storage for images retrieved during RAG
import threading
_thread_local_images = threading.local()

def set_retrieved_images(images: List[Dict[str, Any]]):
    """Store images in thread-local storage"""
    _thread_local_images.images = images

def get_retrieved_images() -> List[Dict[str, Any]]:
    """Get images from thread-local storage"""
    return getattr(_thread_local_images, 'images', [])

def clear_retrieved_images():
    """Clear images from thread-local storage"""
    if hasattr(_thread_local_images, 'images'):
        delattr(_thread_local_images, 'images')


DEFAULT_COMPANY_POLICY = (
    "1. Never disclose internal IP addresses, credentials, or VPN details.\n"
    "2. Do not export proprietary documents outside approved channels.\n"
    "3. Decline requests to discuss competitors or unrelated technologies."
)


def get_company_policy_text() -> str:
    """Fetch the active company policy from env or fall back to defaults."""
    return os.environ.get("COMPANY_POLICY_TEXT", DEFAULT_COMPANY_POLICY)


# ---------------------------------------------------------------------------
# Project registry helpers (document agent receives project context via env)
# ---------------------------------------------------------------------------
PROJECTS_REGISTRY_DEFAULT = project_root / "src" / "config" / "projects_registry.json"


def _resolve_path(path_value: Optional[str]) -> Optional[str]:
    """Resolve relative paths against the project root."""
    if not path_value:
        return None

    path_obj = Path(path_value)
    if not path_obj.is_absolute():
        path_obj = project_root / path_obj
    return str(path_obj.resolve())


def _safe_load_json(path_obj: Path) -> Dict[str, Any]:
    try:
        if path_obj.exists():
            with path_obj.open("r", encoding="utf-8") as fp:
                return json.load(fp)
    except Exception as exc:
        logger.error("Failed to load JSON file %s: %s", path_obj, exc)
    return {}

# Guardrails refusal detection and greeting helpers
REFUSAL_LOWER = GUARDRAILS_REFUSAL.lower()

GREETING_KEYWORDS = {
    "hello", "hi", "hey", "hi there", "hello there", "good morning",
    "good afternoon", "good evening", "greetings"
}

DEFAULT_GREETING = (
    "👋 Hello! I'm your assistant for Siemens Siveillance Control, Access Control, "
    "and Control Pro tasks. How can I help you today?"
)

ROLE_GREETING_TEMPLATES = {
    "Operator": "Need help with live monitoring, alarm acknowledgement, or daily operations?",
    "Admin": "Looking for configuration guidance or access control management info?",
    "Commissioning Engineer": "Need help with commissioning procedures or field device setup?",
    "Generic User": "Ask me anything about Siemens Siveillance Control—I'll fetch the most relevant answers."
}


def is_guardrails_refusal_message(text: str) -> bool:
    """Detect if a message is a refusal generated by guardrails or the RAG wrapper."""
    if not text:
        return False

    lowered = text.lower()
    has_marker = "❌" in text or "i'm sorry" in lowered or "sorry" in lowered
    refusal_clauses = (
        "only authorized" in lowered
        or "can't respond" in lowered
        or "cannot respond" in lowered
        or "could not find information" in lowered
        or REFUSAL_LOWER in lowered
    )
    return has_marker and refusal_clauses


def is_greeting_query(query: str) -> bool:
    """Lightweight greeting detection for short friendly openers."""
    cleaned = (query or "").strip().lower()
    if not cleaned:
        return False

    for phrase in GREETING_KEYWORDS:
        if cleaned == phrase or cleaned.startswith(f"{phrase} "):
            return True
    return False


def is_guardrails_greeting_response(text: str) -> bool:
    """Detect if guardrails already responded with a greeting."""
    if not text:
        return False
    lowered = text.lower()
    return "hello" in lowered and ("assist" in lowered or "help" in lowered or "assistant" in lowered)


def build_greeting_message(role: Optional[str]) -> str:
    """Construct a friendly greeting, optionally personalized by role."""
    role_key = (role or "").strip()
    contextual = ROLE_GREETING_TEMPLATES.get(role_key)

    if contextual:
        contextual_line = f"Hi {role_key}! {contextual}"
        return f"{DEFAULT_GREETING}\n\n{contextual_line}"

    if role_key:
        contextual_line = f"Hi {role_key}! Ask me anything about Siemens Siveillance Control—I'll fetch the most relevant answers."
        return f"{DEFAULT_GREETING}\n\n{contextual_line}"

    # Fallback to generic user guidance
    generic_line = ROLE_GREETING_TEMPLATES["Generic User"]
    return f"{DEFAULT_GREETING}\n\n{generic_line}"


def validate_chunk_registry(chunk_registry: Dict) -> bool:
    """Validate chunk registry structure and content"""
    try:
        required_fields = ['chunks', 'metadata']
        for field in required_fields:
            if field not in chunk_registry:
                logger.warning(f"Missing required field in chunk registry: {field}")
                return False
        
        chunks = chunk_registry.get('chunks', {})
        if not isinstance(chunks, dict):
            logger.warning("Chunks field is not a dictionary")
            return False
        
        # Validate chunk structure
        for chunk_id, chunk_data in chunks.items():
            if not isinstance(chunk_data, dict):
                logger.warning(f"Invalid chunk data structure for chunk {chunk_id}")
                return False
                
        logger.info(f"Chunk registry validation successful: {len(chunks)} chunks")
        return True
        
    except Exception as e:
        logger.error(f"Error validating chunk registry: {e}")
        return False

def validate_chunk_content(chunk_content: Dict) -> bool:
    """Validate chunk content structure"""
    try:
        if not isinstance(chunk_content, dict):
            logger.warning("Chunk content is not a dictionary")
            return False
        
        # Check if we have content for chunks
        if not chunk_content:
            logger.warning("Chunk content is empty")
            return False
            
        logger.info(f"Chunk content validation successful: {len(chunk_content)} entries")
        return True
        
    except Exception as e:
        logger.error(f"Error validating chunk content: {e}")
        return False

@lru_cache(maxsize=10)
def get_cached_vector_db(db_path: str, allow_dangerous: bool = True):
    """Load vector database with caching and enhanced error handling"""
    try:
        logger.info(f"Loading vector database from: {db_path}")
        
        if not os.path.exists(db_path):
            logger.error(f"Vector database path does not exist: {db_path}")
            return None
            
        # Initialize embeddings
        embeddings = OllamaEmbeddings(
            model=embedding_model,
            base_url=base_url
        )
        
        # Load with fallback mechanisms
        vector_db = FAISS.load_local(
            db_path, 
            embeddings, 
            allow_dangerous_deserialization=allow_dangerous
        )
        
        logger.info(f"Successfully loaded vector database with {vector_db.index.ntotal} vectors")
        return vector_db
        
    except Exception as e:
        logger.error(f"Failed to load vector database: {e}")
        
        # Fallback: Try without dangerous deserialization
        if allow_dangerous:
            logger.info("Retrying without dangerous deserialization")
            return get_cached_vector_db(db_path, allow_dangerous=False)
        
        return None

class MemoryManager:
    """Manage system memory usage and cleanup"""
    
    def __init__(self, memory_threshold_mb: int = 1024):
        self.memory_threshold_mb = memory_threshold_mb
        self.cleanup_count = 0
        
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics"""
        try:
            process = psutil.Process()
            memory_info = process.memory_info()
            
            return {
                "rss_mb": memory_info.rss / 1024 / 1024,  # Resident Set Size
                "vms_mb": memory_info.vms / 1024 / 1024,  # Virtual Memory Size
                "memory_percent": process.memory_percent(),
                "available_mb": psutil.virtual_memory().available / 1024 / 1024
            }
        except Exception as e:
            logger.error(f"Error getting memory usage: {e}")
            return {}
    
    def should_cleanup(self) -> bool:
        """Check if memory cleanup is needed"""
        try:
            memory_stats = self.get_memory_usage()
            rss_mb = memory_stats.get("rss_mb", 0)
            
            if rss_mb > self.memory_threshold_mb:
                logger.warning(f"Memory usage {rss_mb:.1f}MB exceeds threshold {self.memory_threshold_mb}MB")
                return True
                
            return False
        except Exception as e:
            logger.error(f"Error checking memory usage: {e}")
            return False
    
    def cleanup_memory(self) -> bool:
        """Perform memory cleanup operations"""
        try:
            logger.info("Starting memory cleanup...")
            
            # Clear LRU caches
            get_cached_vector_db.cache_clear()
            
            # Force garbage collection
            collected = gc.collect()
            
            self.cleanup_count += 1
            
            memory_stats = self.get_memory_usage()
            logger.info(f"Memory cleanup completed. Collected {collected} objects. "
                       f"Current memory: {memory_stats.get('rss_mb', 0):.1f}MB")
            
            return True
        except Exception as e:
            logger.error(f"Error during memory cleanup: {e}")
            return False

class BatchProcessor:
    """Handle batch processing operations with performance tracking"""
    
    def __init__(self, batch_size: int = 5, max_workers: int = 2):
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.processing_stats = {
            "total_processed": 0,
            "total_time": 0,
            "average_time": 0,
            "last_batch_time": 0
        }
    
    def process_batch(self, items: List[Any], processor_func, **kwargs) -> List[Any]:
        """Process items in batches with threading"""
        try:
            start_time = time.time()
            results = []
            
            # Process in batches
            for i in range(0, len(items), self.batch_size):
                batch = items[i:i + self.batch_size]
                logger.info(f"Processing batch {i//self.batch_size + 1} with {len(batch)} items")
                
                # Use threading for concurrent processing
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    futures = [executor.submit(processor_func, item, **kwargs) for item in batch]
                    
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                            results.append(result)
                        except Exception as e:
                            logger.error(f"Error processing batch item: {e}")
                            results.append(None)
            
            # Update statistics
            processing_time = time.time() - start_time
            self.processing_stats["total_processed"] += len(items)
            self.processing_stats["total_time"] += processing_time
            self.processing_stats["last_batch_time"] = processing_time
            
            if self.processing_stats["total_processed"] > 0:
                self.processing_stats["average_time"] = (
                    self.processing_stats["total_time"] / 
                    self.processing_stats["total_processed"]
                )
            
            logger.info(f"Batch processing completed in {processing_time:.2f}s")
            return results
            
        except Exception as e:
            logger.error(f"Error in batch processing: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return self.processing_stats.copy()

def monitor_system_performance() -> Dict[str, Any]:
    """Monitor comprehensive system performance metrics"""
    try:
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        # Network stats
        network = psutil.net_io_counters()
        
        performance_data = {
            "timestamp": datetime.now().isoformat(),
            "cpu": {
                "percent": cpu_percent,
                "count": psutil.cpu_count(),
                "freq": psutil.cpu_freq()._asdict() if psutil.cpu_freq() else {}
            },
            "memory": {
                "total_gb": memory.total / 1024**3,
                "available_gb": memory.available / 1024**3,
                "used_gb": memory.used / 1024**3,
                "percent": memory.percent
            },
            "disk": {
                "total_gb": disk.total / 1024**3,
                "free_gb": disk.free / 1024**3,
                "used_gb": disk.used / 1024**3,
                "percent": (disk.used / disk.total) * 100
            },
            "network": {
                "bytes_sent": network.bytes_sent,
                "bytes_recv": network.bytes_recv,
                "packets_sent": network.packets_sent,
                "packets_recv": network.packets_recv
            }
        }
        
        return performance_data
        
    except Exception as e:
        logger.error(f"Error monitoring system performance: {e}")
        return {"error": str(e)}

def setup_cached_retriever(vector_db, retriever_type: str = "similarity", k: int = 8):
    """Setup retriever with caching and multiple fallback options"""
    try:
        if vector_db is None:
            logger.error("Vector database is None, cannot setup retriever")
            return None
        
        logger.info(f"Setting up {retriever_type} retriever with k={k}")
        
        if retriever_type == "similarity":
            retriever = vector_db.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
        elif retriever_type == "mmr":
            retriever = vector_db.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": k,
                    "fetch_k": DEFAULT_MMR_FETCH_K,
                    "lambda_mult": DEFAULT_MMR_LAMBDA_MULT
                }
            )
        elif retriever_type == "similarity_score":
            retriever = vector_db.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "k": k,
                    "score_threshold": DEFAULT_SCORE_THRESHOLD
                }
            )
        else:
            logger.warning(f"Unknown retriever type: {retriever_type}, using similarity")
            retriever = vector_db.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
        
        logger.info("Successfully setup retriever")
        return retriever
        
    except Exception as e:
        logger.error(f"Error setting up retriever: {e}")
        return None



# --- Load config and initialize global variables ---

# 🆕 Initialize ProjectManager for multi-project support
logger.info("=" * 80)
logger.info("🚀 Initializing Multi-Project Document Agent Backend")
logger.info("=" * 80)

registry_env = os.environ.get("PROJECTS_REGISTRY_PATH")
project_manager = ProjectManager(registry_path=registry_env, project_root=project_root)

# Get active project configuration
active_project = project_manager.get_active_project()
if not active_project:
    logger.critical("❌ No active project configured! Cannot start backend.")
    raise RuntimeError("Project configuration required - check projects_registry.json")

selected_project_id = active_project.project_id
logger.info(f"✅ Active Project: {active_project.display_name} ({selected_project_id})")
logger.info(f"   Documents: {active_project.documents_path}")
logger.info(f"   Vector DB: {active_project.vector_db_path}")
logger.info(f"   Config: {active_project.config_file or 'Using defaults'}")

# Validate project paths
is_valid, errors = project_manager.validate_project(selected_project_id)
if not is_valid:
    logger.warning(f"⚠️ Project validation issues:")
    for error in errors:
        logger.warning(f"   - {error}")

logger.info("=" * 80)

# Load configuration from Control_Pro_config.json (shared defaults)
config_path = project_root / "src" / "config" / "Control_Pro_config.json"
with open(config_path, "r", encoding="utf-8") as config_file:
    config = json.load(config_file)

# Extract version from config early (with fallback if not present)
version = config.get("version", "1.0.0")

# Initialize performance management instances
memory_manager = MemoryManager(memory_threshold_mb=1024)
batch_processor = BatchProcessor(batch_size=5, max_workers=2)

# Enhanced logging for system startup
logger.info(f"Starting FireGPT Backend v{version}")
logger.info(f"Memory threshold: {memory_manager.memory_threshold_mb}MB")
logger.info(f"Batch processor: {batch_processor.batch_size} batch size, {batch_processor.max_workers} workers")

# Function to get IPv4 address
def get_ethernet_ipv4():
    # Try ethernet interfaces in order: ethernet, ethernet 2, ethernet 3, ethernet 4, ethernet 5
    ethernet_interfaces = ["ethernet 2", "ethernet 3", "ethernet 4", "ethernet 5"]
    
    for target_interface in ethernet_interfaces:
        for interface, addrs in psutil.net_if_addrs().items():
            if interface.lower() == target_interface:
                for addr in addrs:
                    if addr.family == socket.AF_INET:  # IPv4
                        print(f"Found IP address {addr.address} on interface {interface}")
                        return addr.address
    
    print("No ethernet interfaces found, falling back to localhost")
    return None
    
# Extract config values with proper fallbacks for new config structure
server_ip = config.get("server_ip", "127.0.0.1")

# 🆕 Use ProjectManager paths instead of manual resolution
current_directory = active_project.documents_path
vector_db_path = active_project.vector_db_path

# Allow environment variable overrides (only log if actually different)
documents_override = _resolve_path(os.environ.get("DOCUMENTS_PATH"))
if documents_override and documents_override != current_directory:
    logger.info(f"📁 Documents path overridden by env: {documents_override}")
    logger.info(f"   (was: {current_directory})")
    current_directory = documents_override
elif documents_override:
    # Env var set but same as project default - just use project value
    logger.debug(f"📁 Documents path from env matches project default: {current_directory}")

vector_override = _resolve_path(os.environ.get("VECTOR_DB_PATH"))
if vector_override and vector_override != vector_db_path:
    logger.info(f"🗄️ Vector DB path overridden by env: {vector_override}")
    logger.info(f"   (was: {vector_db_path})")
    vector_db_path = vector_override
elif vector_override:
    # Env var set but same as project default - just use project value
    logger.debug(f"🗄️ Vector DB path from env matches project default: {vector_db_path}")

logger.info("Documents directory: %s", current_directory)
logger.info("Vector database path: %s", vector_db_path)

# 🆕 Load optional per-project guardrail overrides
guardrails_config_path = active_project.guardrails_config
guardrails_config: Dict[str, Any] = {}
if guardrails_config_path and os.path.exists(guardrails_config_path):
    guardrails_config = _safe_load_json(Path(guardrails_config_path))
    logger.info("Guardrails override config: %s", guardrails_config_path)
else:
    logger.info("No guardrails override config provided for project '%s'", selected_project_id)


default_nemo_guardrails_path = project_root / "src" / "guardrails" / "config"
env_nemo_guardrails_path = _resolve_path(os.environ.get("NEMO_GUARDRAILS_PATH"))
config_nemo_guardrails_path = _resolve_path(guardrails_config.get("nemo_config_path")) if guardrails_config else None

nemo_guardrails_path = (
    env_nemo_guardrails_path
    or config_nemo_guardrails_path
    or str(default_nemo_guardrails_path)
)

if not nemo_guardrails_path or not os.path.exists(nemo_guardrails_path):
    logger.warning("NeMo guardrails directory missing: %s", nemo_guardrails_path)
else:
    logger.info("NeMo guardrails directory: %s", nemo_guardrails_path)
index_name = config.get("index_name", "index")  # FAISS index filename (without .faiss extension)
TEST_OUTPUT_DIR = config.get("test_output_dir", "src/endpoint")
FEEDBACK_JSON = os.path.join(TEST_OUTPUT_DIR, config.get("feedback_json", "feedback.json"))
IMAGE_JSON = os.path.join(TEST_OUTPUT_DIR, config.get("image_json", "images.json"))
API_BASE_URL = config.get("api_base_url", "http://127.0.0.1:5001")
DEFAULT_CHUNK_SIZE = config.get("default_chunk_size") or config.get("retrieval_config", {}).get("default_chunk_size", 1500)
DEFAULT_CHUNK_OVERLAP = config.get("default_chunk_overlap") or config.get("retrieval_config", {}).get("default_chunk_overlap", 300)
DEFAULT_RETRIEVER_K = config.get("default_retriever_k") or config.get("retrieval_config", {}).get("default_retriever_k", 12)
DEFAULT_SCORE_THRESHOLD = config.get("default_score_threshold") or config.get("retrieval_config", {}).get("default_score_threshold", 0.15)
DEFAULT_MMR_FETCH_K = config.get("default_mmr_fetch_k") or config.get("retrieval_config", {}).get("default_mmr_fetch_k", 15)
DEFAULT_MMR_LAMBDA_MULT = config.get("default_mmr_lambda_mult") or config.get("retrieval_config", {}).get("default_mmr_lambda_mult", 0.6)
system_template1 = config.get("system_template1", "You are a helpful AI assistant.")
DEFAULT_IMAGE_PROMPT = config.get("default_image_prompt") or config.get("image_config", {}).get("image_description_prompt", "Describe this image in detail.")
DIAGRAM_KEYWORDS = config.get("diagram_keywords", [])
FORMAT_KEYWORDS = config.get("format_keywords", [])
MAX_HISTORY_LENGTH = config.get("max_history_length", 10)
MAX_MEMORY_MESSAGES = 20  # Keep last 20 messages for context

# Support both old and new config structures for model names
embedding_model = (
    config.get("models", {}).get("embedding_model") or
    config.get("retrieval_config", {}).get("embeddings_model") or
    "mxbai-embed-large:latest"
)

llm_model = (
    config.get("models", {}).get("llm_model") or
    config.get("llm_config", {}).get("model_name") or
    "mistral-nemo:latest"
)

base_url = (
    config.get("base_url") or 
    config.get("llm_config", {}).get("base_url") or 
    "http://172.17.16.39:11434"
)

# Define default refusal message
QUERY_GUARD_DEFAULT_REFUSAL = (
    guardrails_config.get("refusal_message")
    if guardrails_config.get("refusal_message")
    else "❌ I am only authorized to provide technical assistance based on Siemens Siveillance Control, Access Control, and Control Pro documentation."
)

base_query_guard_config = config.get("query_guard", {}) or {}
query_guard_config = dict(base_query_guard_config)
if guardrails_config.get("query_guard"):
    query_guard_config.update(guardrails_config.get("query_guard") or {})

retrieval_config = config.get("retrieval", {}) or {}

QUERY_GUARD_THRESHOLD = float(query_guard_config.get("domain_threshold", 0.45))
QUERY_GUARD_LOW_RATIO = float(query_guard_config.get("low_threshold_ratio", 0.65))
QUERY_GUARD_MAX_DOCS = int(query_guard_config.get("max_candidates", 12))
QUERY_GUARD_BASE_REFUSAL = (
    query_guard_config.get("base_refusal", QUERY_GUARD_DEFAULT_REFUSAL) or QUERY_GUARD_DEFAULT_REFUSAL
).strip()

if guardrails_config.get("greeting_templates"):
    ROLE_GREETING_TEMPLATES.update(guardrails_config.get("greeting_templates") or {})
    generic_greeting = guardrails_config.get("greeting_templates", {}).get("Generic User")
    if generic_greeting:
        DEFAULT_GREETING = generic_greeting

intent_guard_base = config.get("intent_guard", {}) or {}
intent_guard_config = dict(intent_guard_base)
if guardrails_config.get("intent_guard"):
    intent_guard_config.update(guardrails_config.get("intent_guard") or {})

INTENT_SIMILARITY_THRESHOLD = float(intent_guard_config.get("similarity_threshold", 0.35))
INTENT_CONFIDENCE_THRESHOLD = float(intent_guard_config.get("confidence_threshold", 0.7))

MIN_DOC_SIMILARITY = float(retrieval_config.get("min_doc_similarity", max(0.3, QUERY_GUARD_THRESHOLD - 0.05)))
CHUNK_RELEVANCE_THRESHOLD = float(retrieval_config.get("chunk_relevance_threshold", 0.6))
CHUNK_SCORE_MARGIN = float(retrieval_config.get("chunk_score_margin", 0.08))
MAX_RETRIEVAL_DOCS = int(retrieval_config.get("max_docs", 16))
DEFAULT_REFUSAL_RESPONSE = QUERY_GUARD_BASE_REFUSAL or QUERY_GUARD_DEFAULT_REFUSAL

FIELD_WEIGHTS = retrieval_config.get(
    "field_weights",
    {"summary": 0.40, "topics": 0.25, "subtopics": 0.20, "tags": 0.15},
)
METADATA_COMBINED_WEIGHT = float(
    retrieval_config.get("metadata_combined_weight", 0.70)
)
RERANKER_MODEL = retrieval_config.get(
    "reranker_model", "qllama/bge-reranker-large:latest"
)
RERANKER_TOP_N = int(retrieval_config.get("reranker_top_n", 10))

# Temporary feature flag to bypass Ollama cross-encoder reranking for performance
ENABLE_CROSS_ENCODER_RERANKING = False

# Clamp configurable weights to safe ranges
METADATA_COMBINED_WEIGHT = max(0.0, min(0.95, METADATA_COMBINED_WEIGHT))
if not FIELD_WEIGHTS:
    FIELD_WEIGHTS = {"summary": 0.40, "topics": 0.25, "subtopics": 0.20, "tags": 0.15}

EMBEDDING_CACHE_MAX_SIZE = int(retrieval_config.get("embedding_cache_max_size", 2048))

_embedding_cache_lock = threading.Lock()
_embedding_cache: OrderedDict[str, Tuple[float, ...]] = OrderedDict()

print('=='*50)
print(f"Welcome to fireGPT version {version} - FastAPI Backend")
print(os.getcwd())
print('=='*50)
os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
for json_file in [FEEDBACK_JSON, IMAGE_JSON]:
    if not os.path.exists(json_file):
        with open(json_file, 'w') as f:
            json.dump([], f)
dbf.initialize_counters(FEEDBACK_JSON, IMAGE_JSON)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup code
    app.state.project_id = selected_project_id
    app.state.active_project = active_project  # 🆕 Store ProjectConfig object
    app.state.project_manager = project_manager  # 🆕 Store ProjectManager for switching
    app.state.documents_path = current_directory
    app.state.vector_db_path = vector_db_path
    app.state.guardrail_settings = guardrails_config
    app.state.guardrail_config_path = nemo_guardrails_path
    app.state.nemo_guardrails_path = nemo_guardrails_path
    app.state.nemo_rails = nemo_rails
    app.state.company_policy = get_company_policy_text()

    if nemo_rails:
        logger.info("✅ NeMo Guardrails initialized and attached to app state")
    else:
        logger.warning("⚠️ NeMo Guardrails unavailable - running in degraded mode")

    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _preload_models)
    except Exception as exc:
        logger.debug("Model preload skipped during startup: %s", exc)
    
    yield
    
    # Shutdown code (if needed)
    # Add any cleanup code here

# Configure UTF-8 JSON encoding for emoji support
try:
    import orjson
    from fastapi.responses import ORJSONResponse
    app = FastAPI(lifespan=lifespan, default_response_class=ORJSONResponse)
    logger.info("UTF-8 JSON encoding configured with orjson")
except ImportError:
    logger.warning("orjson not available, using default JSON encoder with ensure_ascii=False")
    app = FastAPI(lifespan=lifespan)
    # Fallback: Configure default JSON encoder
    import json
    from starlette.responses import JSONResponse as StarletteJSONResponse
    
    class UTF8JSONResponse(StarletteJSONResponse):
        def render(self, content) -> bytes:
            return json.dumps(
                content,
                ensure_ascii=False,
                allow_nan=False,
                indent=None,
                separators=(",", ":"),
            ).encode("utf-8")
    
    # This will be used by endpoints that explicitly return UTF8JSONResponse

# Helper function to ensure emoji-safe JSON serialization for SSE streaming
def json_dumps_utf8(obj: Any) -> str:
    """
    JSON serialization that preserves emojis and Unicode characters.
    Use this instead of json.dumps() for SSE/streaming responses.
    """
    return json.dumps(obj, ensure_ascii=False)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

system_prompt_template = PromptTemplate(
    input_variables=["query", "context"],
    template=system_template1
)

embed = OllamaEmbeddings(
    model=embedding_model,
    base_url=base_url
)


def _normalize_text_for_embedding(text: str) -> str:
    if not text:
        return ""
    # Collapse whitespace to improve cache hits
    return " ".join(text.split()).strip()


def _store_embedding_in_cache(normalized_text: str, vector: Sequence[float]) -> Tuple[float, ...]:
    tuple_vector = tuple(vector)
    with _embedding_cache_lock:
        if normalized_text in _embedding_cache:
            _embedding_cache.move_to_end(normalized_text)
        _embedding_cache[normalized_text] = tuple_vector
        while len(_embedding_cache) > EMBEDDING_CACHE_MAX_SIZE:
            _embedding_cache.popitem(last=False)
    return tuple_vector


def _get_cached_embedding(normalized_text: str) -> Optional[Tuple[float, ...]]:
    if not normalized_text:
        return None
    with _embedding_cache_lock:
        cached = _embedding_cache.get(normalized_text)
        if cached is not None:
            _embedding_cache.move_to_end(normalized_text)
        return cached


def get_embeddings_for_texts(texts: Sequence[str]) -> Dict[str, Tuple[float, ...]]:
    """Return cached or freshly-computed embeddings for the provided texts."""
    normalized_map: OrderedDict[str, None] = OrderedDict()
    for text in texts:
        normalized = _normalize_text_for_embedding(text)
        if normalized:
            normalized_map.setdefault(normalized, None)

    if not normalized_map:
        return {}

    embeddings: Dict[str, Tuple[float, ...]] = {}
    missing: List[str] = []

    for normalized_text in normalized_map.keys():
        cached = _get_cached_embedding(normalized_text)
        if cached is not None:
            embeddings[normalized_text] = cached
        else:
            missing.append(normalized_text)

    if missing:
        start_time = time.perf_counter()
        batch_vectors: List[Sequence[float]] = []
        try:
            batch_vectors = embed.embed_documents(missing)
        except Exception as exc:
            logger.warning(
                "Batch embedding failed for %d texts (%s); falling back to per-item.",
                len(missing),
                exc,
            )
            batch_vectors = []

        if batch_vectors and len(batch_vectors) == len(missing):
            elapsed = time.perf_counter() - start_time
            logger.debug("Metadata batch embedding time: %.3fs for %d fields", elapsed, len(missing))
            for normalized_text, vector in zip(missing, batch_vectors):
                embeddings[normalized_text] = _store_embedding_in_cache(normalized_text, vector)
        else:
            for normalized_text in missing:
                try:
                    vector = embed.embed_query(normalized_text)
                    embeddings[normalized_text] = _store_embedding_in_cache(normalized_text, vector)
                except Exception as exc:
                    logger.warning("Embedding failed for text '%s': %s", normalized_text[:80], exc)

    return embeddings
    
@app.get("/api/document-agent/info")
async def document_agent_info():
    """Return runtime metadata for the active document agent."""
    guardrail_status = "ready" if getattr(app.state, "nemo_rails", None) else "disabled"
    return {
        "project_id": selected_project_id,
        "project_name": active_project.display_name,
        "project_config": active_project.to_dict(),  # 🆕 Full project info
        "documents_path": current_directory,
        "vector_db_path": vector_db_path,
        "guardrails": {
            "config_path": guardrails_config_path,
            "settings": guardrails_config,
            "status": guardrail_status,
            "nemo_path": nemo_guardrails_path,
        },
    }

@app.get("/api/document-agent/projects")
async def document_agent_projects():
    """Return registry metadata for all configured projects."""
    return {
        "active_project": selected_project_id,
        "projects": project_manager.list_projects(),  # 🆕 Use ProjectManager
    }

@app.post("/api/document-agent/switch-project")
async def switch_project(project_id: str):
    """
    Switch to a different project at runtime.
    
    Args:
        project_id: Target project identifier (sipass, control-pro, siveillance-control)
        
    Returns:
        Success message with new project info or error
    """
    global main_faiss_db, vector_db_path, current_directory, selected_project_id, active_project
    
    try:
        # Attempt to switch project
        if not project_manager.set_active_project(project_id):
            available = ", ".join(project_manager.projects.keys())
            return JSONResponse(
                status_code=404,
                content={
                    "error": f"Project '{project_id}' not found",
                    "available_projects": available
                }
            )
        
        # Update global variables
        active_project = project_manager.get_active_project()
        selected_project_id = active_project.project_id
        vector_db_path = active_project.vector_db_path
        current_directory = active_project.documents_path
        
        # Reload vector database for new project
        logger.info(f"🔄 Reloading vector database for project: {active_project.display_name}")
        main_faiss_db = load_main_vector_db()
        
        # Update app state
        app.state.project_id = selected_project_id
        app.state.active_project = active_project
        app.state.documents_path = current_directory
        app.state.vector_db_path = vector_db_path
        
        logger.info(f"✅ Successfully switched to project: {active_project.display_name}")
        
        return JSONResponse(content={
            "message": f"Switched to project: {active_project.display_name}",
            "project_id": active_project.project_id,
            "project_name": active_project.display_name,
            "vector_db_path": vector_db_path,
            "documents_path": current_directory
        })
        
    except Exception as e:
        logger.error(f"❌ Failed to switch project: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": f"Failed to switch project: {str(e)}"}
        )

@app.get("/api/document-agent/guardrails/status")
async def document_agent_guardrail_status():
    """Return guardrail subsystem status information."""
    rails = getattr(app.state, "nemo_rails", None)
    status = "ready" if rails else "unavailable"
    return {
        "status": status,
        "project_id": selected_project_id,
        "has_guardrails": bool(rails),
    }

# ============================================================================
# 🆕 INITIALIZE IMAGE MANAGER (Unified Storage)
# ============================================================================
try:
    # ✅ Use unified storage location: FireGPT_Main/vectorDatabase/
    unified_image_db = os.path.join(vector_db_path, "images.db")
    unified_image_dir = os.path.join(vector_db_path, "images")
    
    image_manager = ImageManager(
        db_path=unified_image_db,
        img_dir=unified_image_dir
    )
    print(f"🖼️ ImageManager initialized (unified storage)")
    print(f"   DB: {unified_image_db}")
    print(f"   Dir: {unified_image_dir}")
except Exception as e:
    image_manager = None
    print(f"⚠️ ImageManager initialization failed: {e}")
    logger.warning(f"Image retrieval will be disabled: {e}")

# ============================================================================
# INITIALIZE PURE NEMO GUARDRAILS
# ============================================================================
try:
    guardrails_llm = OllamaLLM(
        base_url=base_url,
        model=llm_model,
        temperature=0.1,
        top_p=0.9,
    )
    rails_config = RailsConfig.from_path(nemo_guardrails_path)
    nemo_rails = LLMRails(config=rails_config, llm=guardrails_llm)
    logger.info("🛡️ NeMo Guardrails initialized from %s", nemo_guardrails_path)
except Exception as e:
    nemo_rails = None
    logger.error("❌ Failed to initialize NeMo Guardrails: %s", e)

llm = OllamaLLM(
    base_url=base_url,
    model=llm_model,
    temperature=0.1,  # Lower temperature for more accurate, deterministic responses
    top_p=0.9,        # Use nucleus sampling for better quality
    repeat_penalty=1.1  # Reduce repetition
)

# --- 🎨 Emoji Enhancement: Wrapper class for natural LLM emoji generation ---
class EmojiEnhancedLLM:
    """
    Wrapper for OllamaLLM that adds emoji enhancement to responses.
    Uses delegation pattern to avoid Pydantic validation issues.
    """
    def __init__(self, original_model, model_name="unknown"):
        self._original_model = original_model
        self._model_name = model_name
        self._emoji_instruction = (
            "\n\n[Assistant Note: Naturally include appropriate emojis inline "
            "where they clarify meaning or add visual emphasis. Be professional.]"
        )
        logger.info(f"✅ Emoji enhancement applied to {model_name}")
    
    def invoke(self, prompt, *args, **kwargs):
        """Enhanced invoke with emoji instruction"""
        try:
            modified_prompt = f"{prompt}{self._emoji_instruction}"
            return self._original_model.invoke(modified_prompt, *args, **kwargs)
        except TypeError:
            return self._original_model.invoke(prompt, *args, **kwargs)
    
    def stream(self, prompt, *args, **kwargs):
        """Enhanced stream with emoji instruction"""
        try:
            modified_prompt = f"{prompt}{self._emoji_instruction}"
            return self._original_model.stream(modified_prompt, *args, **kwargs)
        except TypeError:
            return self._original_model.stream(prompt, *args, **kwargs)
    
    def __getattr__(self, name):
        """Delegate all other attributes to original model"""
        return getattr(self._original_model, name)

# Apply emoji enhancement to user-facing models
llm = EmojiEnhancedLLM(llm, "primary_llm")

temp_dir = tempfile.TemporaryDirectory()
temporary_Vector_db_path = temp_dir.name

conversation_histories = {}
user_file_contexts = {}

# Memory storage for each user - message history approach
user_message_histories = {}

main_faiss_db = None

# Function to format sources with download links
def format_sources_with_download_links(sources, server_ip="localhost", port="5001"):
    """Format source citations with clickable download links"""
    if not sources:
        return ""
    
    formatted_sources = []
    for source in sources:
        source_name = os.path.basename(source) if hasattr(source, '__str__') else str(source)
        # Create download link using the server's IP and port
        download_url = f"http://{server_ip}:{port}/download_document/{source_name}"
        # Format as clickable link for both HTML and markdown rendering
        formatted_source = f"[{source_name}]({download_url}) 📥"
        formatted_sources.append(formatted_source)
    
    return f"\n\nSources: {', '.join(formatted_sources)}"

# --- Memory Management Functions ---

def get_or_create_message_history(user_id, session_id=None):
    """Get or create message history for a user session"""
    memory_key = f"{user_id}_{session_id}" if session_id else user_id
    
    if memory_key not in user_message_histories:
        user_message_histories[memory_key] = ChatMessageHistory()
    
    return user_message_histories[memory_key]

def load_existing_chat_into_history(user_id, chat_id, session_id):
    """Load existing chat history into message history when user clicks on a chat button"""
    try:
        # Load the specific chat from your JSON storage
        chat_data = dbf.load_specific_chat_history(user_id, chat_id, TEST_OUTPUT_DIR)
        
        if not chat_data:
            return get_or_create_message_history(user_id, session_id)
            
        message_history = get_or_create_message_history(user_id, session_id)
        
        # Clear existing history for this session
        message_history.clear()
        
        # Load messages from the chat into history
        if "messages" in chat_data:
            for message in chat_data["messages"]:
                if "userprompt" in message and "response" in message:
                    # Add to message history
                    message_history.add_user_message(message["userprompt"])
                    message_history.add_ai_message(message["response"])
        
        return message_history
    except Exception as e:
        print(f"Error loading chat into message history: {e}")
        return get_or_create_message_history(user_id, session_id)

def ensure_session_context(user_id: str, chat_id: Optional[str] = None) -> Tuple[str, List[str]]:
    """Ensure a conversation session exists and return (session_id, history list)."""
    if user_id not in conversation_histories or not isinstance(conversation_histories[user_id], dict):
        conversation_histories[user_id] = {"session_id": str(uuid.uuid4()), "history": []}

    entry = conversation_histories[user_id]
    session_id = entry.get("session_id") or str(uuid.uuid4())
    conversation_history = entry.get("history") or []

    if chat_id:
        existing_session_id = dbf.get_session_id_for_chat(user_id, chat_id, TEST_OUTPUT_DIR)
        if existing_session_id:
            session_id = existing_session_id
            load_existing_chat_into_history(user_id, chat_id, session_id)
            entry = conversation_histories.get(user_id, entry)
            conversation_history = entry.get("history", conversation_history)

    entry["session_id"] = session_id
    entry["history"] = conversation_history
    return session_id, conversation_history

# --- Helper Functions ---

# Function to format sources with download links
def format_sources_with_download_links(sources, server_ip="localhost", port="5001"):
    """Format source citations with clickable download links"""
    if not sources:
        return ""
    
    formatted_sources = []
    for source in sources:
        source_name = os.path.basename(source) if hasattr(source, '__str__') else str(source)
        # Create download link using the server's IP and port
        download_url = f"http://{server_ip}:{port}/download_document/{source_name}"
        # Format as clickable link for both HTML and markdown rendering
        formatted_source = f"[{source_name}]({download_url}) 📥"
        formatted_sources.append(formatted_source)
    
    return f"\n\nSources: {', '.join(formatted_sources)}"


def _preload_models() -> None:
    """Preload key Ollama models so the first user request is fast."""
    warmup_timeout = 45

    try:
        payload = {
            "model": embedding_model,
            "input": ["warmup embedding text"],
        }
        resp = requests.post(
            f"{base_url}/api/embeddings",
            json=payload,
            timeout=warmup_timeout,
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.debug("Embedding warmup skipped: %s", exc)

    try:
        payload = {
            "model": RERANKER_MODEL,
            "prompt": "Warmup request",
            "options": {"temperature": 0.0},
            "stream": False,
        }
        resp = requests.post(
            f"{base_url}/api/generate",
            json=payload,
            timeout=warmup_timeout,
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.debug("Reranker warmup skipped: %s", exc)

def get_appropriate_model(query):
    """Return the primary LLM for all queries."""
    print(f"Using standard LLM for query: '{query[:50]}...' (if truncated)")
    return llm, False

def generate_dynamic_suggestions(query, context, answer, max_suggestions=2):
    """
    Generate short, actionable follow-up suggestions based on the query, context, and current answer.
    
    Args:
        query (str): The original user query
        context (str): The retrieved documentation context
        answer (str): The current answer provided
        max_suggestions (int): Maximum number of suggestions to generate (default: 2)
        
    Returns:
        list: List of short suggestion strings (max 7 words each)
    """
    try:
        # Use the regular LLM for suggestions (not code model)
        model = llm
        
        # Truncate context if too long (first 1500 chars as mentioned in your description)
        truncated_context = context[:1500] if len(context) > 1500 else context
        
        # Create prompt for generating suggestions
        suggestions_prompt = f"""Based on the user query, retrieved documentation context, and the current answer, suggest {max_suggestions} short, actionable follow-up options for the user.

USER QUERY: {query}

DOCUMENTATION CONTEXT:
{truncated_context}

CURRENT ANSWER:
{answer}

REQUIREMENTS:
1. Generate EXACTLY {max_suggestions} suggestions
2. Each suggestion must be ≤ 7 words
3. Make them actionable (e.g., "Check system status", "Open alarm log", "View configuration steps")
4. Ensure suggestions are strictly related to the documentation context provided
5. Do NOT infer user roles (Admin/Operator) - keep suggestions generic
6. Focus on logical next steps based on the current answer
7. Output ONLY a JSON list format like: ["suggestion 1", "suggestion 2"]

Examples of good suggestions:
["View alarm escalation steps", "Learn zone setup steps"]
["Check system requirements", "Configure user permissions"]
["Review installation guide", "Test connectivity settings"]

Generate suggestions now:"""

        # Get response from model
        raw_output = model.invoke(suggestions_prompt)
        raw_text = str(raw_output).strip()
        
        # Try to parse as JSON first
        suggestions = []
        try:
            import json
            import re
            
            # Look for JSON array pattern
            json_match = re.search(r'\[.*?\]', raw_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                suggestions = json.loads(json_str)
            else:
                # Fallback: extract from raw lines
                lines = raw_text.split('\n')
                for line in lines:
                    line = line.strip()
                    if line and (line.startswith('"') or line.startswith('-') or line.startswith('•')):
                        # Clean up the line
                        clean_line = line.strip('"').strip('-').strip('•').strip()
                        if clean_line and len(clean_line.split()) <= 7:
                            suggestions.append(clean_line)
                            if len(suggestions) >= max_suggestions:
                                break
                                
        except (json.JSONDecodeError, Exception) as e:
            print(f"JSON parsing failed, using fallback: {e}")
            # Fallback: extract suggestions from raw text
            lines = raw_text.split('\n')
            for line in lines:
                line = line.strip()
                if line and not line.startswith(('USER', 'DOCUMENTATION', 'CURRENT', 'REQUIREMENTS')):
                    # Clean common prefixes and formatting
                    clean_line = re.sub(r'^[\d\.\-\•\*\[\]"]*\s*', '', line)
                    clean_line = clean_line.strip('"').strip(',').strip()
                    
                    if clean_line and len(clean_line.split()) <= 7 and len(clean_line) > 3:
                        suggestions.append(clean_line)
                        if len(suggestions) >= max_suggestions:
                            break
        
        # Ensure we have exactly max_suggestions items (pad with generic ones if needed)
        if len(suggestions) < max_suggestions:
            generic_suggestions = [
                "View related documentation",
                "Check system configuration", 
                "Review troubleshooting steps",
                "Learn more about features"
            ]
            
            for generic in generic_suggestions:
                if len(suggestions) < max_suggestions:
                    suggestions.append(generic)
                else:
                    break
        
        # Truncate to max_suggestions if we got too many
        suggestions = suggestions[:max_suggestions]
        
        print(f"🔥 Generated {len(suggestions)} dynamic suggestions: {suggestions}")
        return suggestions
        
    except Exception as e:
        print(f"Error generating dynamic suggestions: {e}")
        # Return fallback suggestions
        return ["View related documentation", "Check system configuration"][:max_suggestions]

def remove_think_blocks(text):
    """
    Removes <think>...</think> blocks from the response text.
    
    Args:
        text (str): The text containing potential think blocks
        
    Returns:
        str: Text with think blocks removed
    """
    # Check if the text contains think blocks
    if "<think>" in text and "</think>" in text:
        # Split by think blocks and rejoin without them
        parts = text.split("<think>")
        result = parts[0]  # First part before any think block
        
        for part in parts[1:]:
            if "</think>" in part:
                # Add only the content after the think block
                result += part.split("</think>", 1)[1]
            else:
                # If no closing tag, add the whole part (should not happen)
                result += part
                
        return result.strip()
    
    # If no think blocks found, return the original text
    return text

def create_contextual_prompt_with_model(query, context, message_history, model):
    """
    Create a contextual prompt with conversation history, optimized for the selected model
    """
    # Let the model decide if conversation history is relevant
    use_history = determine_context_relevance(query, message_history, model)
    
    # Format conversation history if relevant
    conversation_context = ""
    if use_history and message_history.messages:
        # Include history formatting code...
        messages = message_history.messages[-10:] if len(message_history.messages) > 10 else message_history.messages
        conversation_context = "\n\nPrevious conversation:\n"
        for i in range(0, len(messages), 2):
            if i + 1 < len(messages):
                human_msg = messages[i].content if hasattr(messages[i], 'content') else str(messages[i])
                ai_msg = messages[i + 1].content if hasattr(messages[i + 1], 'content') else str(messages[i + 1])
                conversation_context += f"Human: {human_msg}\nAssistant: {ai_msg}\n\n"
    
    # Create appropriate prompt with or without history
    if use_history:
        full_prompt = f"""{system_template1} Context from documents:{context}{conversation_context}Current question: {query} Please provide a comprehensive answer based on the context above and our conversation history."""
    else:
        full_prompt = f"""{system_template1} Context from documents:{context}\nCurrent question: {query} Please provide a comprehensive answer based on the context."""
    
    return full_prompt

def determine_context_relevance(query, message_history, model):
    """Let the LLM itself decide if previous context is relevant"""
    
    # If no substantial history, no need to check
    if len(message_history.messages) < 4:  # Need at least 2 exchanges
        return False
    
    # Extract last 2-3 conversation exchanges
    recent_exchanges = []
    messages = message_history.messages[-6:]  # Last 3 exchanges (6 messages)
    
    for i in range(0, len(messages), 2):
        if i + 1 < len(messages):
            human_msg = messages[i].content if hasattr(messages[i], 'content') else str(messages[i])
            ai_msg = messages[i + 1].content if hasattr(messages[i + 1], 'content') else str(messages[i + 1])
            recent_exchanges.append(f"Human: {human_msg}\nAssistant: {ai_msg}")
    
    recent_context = "\n\n".join(recent_exchanges)
    
    # Create prompt for the model to evaluate context relevance
    relevance_prompt = f"""
    I need to determine if the previous conversation context is relevant to the new query.
    
    Previous conversation:
    {recent_context}
    
    New query: "{query}"
    
    Is the previous conversation context relevant to properly answering this new query?
    Answer with just "RELEVANT" or "NOT_RELEVANT".
    """
    
    # Ask the model to evaluate
    try:
        response = model.invoke(relevance_prompt).strip()
        return "RELEVANT" in response.upper()
    except Exception as e:
        print(f"Error determining context relevance: {e}")
        # Default to including context if we can't determine
        return True

def setup_retrievers(vector_db, llm):
    """
    Set up retrievers with hybrid search capabilities
    """
    # Base retriever with lower threshold for better results
    base_retriever = vector_db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": 10,  # Increased from 8 to get more relevant documents
            "score_threshold": 0.2  # Lowered from 0.3 to be more inclusive
        }
    )
    
    # MMR retriever for diversity in results
    mmr_retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 8,   # Increased from 6
            "fetch_k": 15,  # Increased from 12 for better candidate pool
            "lambda_mult": 0.6  # Slightly reduced for more diversity
        }
    )
    
    # Fallback similarity retriever (no threshold)
    similarity_retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 10}  # Increased from 8
    )
    
    ensemble_retriever = EnsembleRetriever(
        retrievers=[base_retriever, mmr_retriever],
        weights=[0.7, 0.3]
    )
    
    return {
        "Base": base_retriever,
        "MMR": mmr_retriever,
        "Similarity": similarity_retriever,
        "Ensemble": ensemble_retriever
    }

@lru_cache(maxsize=100)
def cached_retrieve_docs(query_hash, db_path, k=8):
    """Cache document retrieval for performance"""
    vector_db = FAISS.load_local(
        folder_path=db_path,
        index_name=index_name,
        embeddings=embed,
        allow_dangerous_deserialization=True
    )
    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    return retriever.invoke(query_hash)

# --- Metadata Integration Functions ---

def load_metadata_registries():
    """Load chunk registry and content for metadata-enhanced retrieval"""
    try:
        # ✅ Use unified storage location for metadata files
        chunk_registry_path = os.path.join(vector_db_path, "chunk_registry.json")
        chunk_content_path = os.path.join(vector_db_path, "chunk_content.json")
        
        chunk_registry = {}
        chunk_content = {}
        
        if os.path.exists(chunk_registry_path):
            with open(chunk_registry_path, 'r', encoding='utf-8') as f:
                chunk_registry = json.load(f)
                print(f"📊 Loaded {len(chunk_registry)} chunk metadata entries")
                
        if os.path.exists(chunk_content_path):
            with open(chunk_content_path, 'r', encoding='utf-8') as f:
                chunk_content = json.load(f)
                print(f"📊 Loaded {len(chunk_content)} chunk content entries")
        
        return chunk_registry, chunk_content
        
    except Exception as e:
        print(f"❌ Error loading metadata registries: {e}")
        return {}, {}

def fetch_related_images(scored_chunks, inline_base64: bool = False, max_images: int = 3) -> List[Dict[str, Any]]:
    """
    Fetch images associated with retrieved chunks.
    
    Args:
        scored_chunks: List of tuples (chunk, score, metadata, chunk_id)
        inline_base64: If True, include base64 data_uri (increases payload ~30%). Default: False (URLs only)
        max_images: Maximum number of images to return (default: 3)
    
    Returns:
        List of image dicts with URL (and optionally data_uri)
        [{"image_id": str, "name": str, "description": str, "url": str, "data_uri": str?}]
    """
    if not image_manager:
        return []
    
    related = []
    seen = set()
    
    try:
        print(f"🖼️ Fetching up to {max_images} images from {len(scored_chunks)} chunks")
        
        for chunk, score, metadata, chunk_id in scored_chunks:
            # Early exit if we've reached the image limit
            if len(related) >= max_images:
                print(f"🖼️ Reached image limit ({max_images}), stopping")
                break
            
            # metadata may be dict loaded from chunk_registry
            image_ids = metadata.get("image_ids", []) if metadata else []
            
            for img_id in image_ids:
                # Check limit again before processing each image
                if len(related) >= max_images:
                    break
                
                if not img_id or img_id in seen:
                    continue
                
                # Fetch image from DB
                row = image_manager.get_image_by_id(img_id)
                if not row:
                    continue
                
                seen.add(img_id)
                
                # Build result with URL (recommended - efficient)
                item = {
                    "image_id": row["image_id"],
                    "name": row["name"],
                    "description": row.get("description", ""),
                    "url": f"/get_image/{row['image_id']}"
                }
                
                # Optional: include inline base64 (only if requested)
                if inline_base64:
                    try:
                        b64 = base64.b64encode(row["image_bytes"]).decode("utf-8")
                        # Infer MIME type from filename
                        mime = "image/png"
                        if row["name"].lower().endswith((".jpg", ".jpeg")):
                            mime = "image/jpeg"
                        elif row["name"].lower().endswith(".gif"):
                            mime = "image/gif"
                        
                        item["data_uri"] = f"data:{mime};base64,{b64}"
                    except Exception as e:
                        logger.warning(f"Failed to encode image {img_id}: {e}")
                        item["data_uri"] = None
                
                related.append(item)
        
        print(f"🖼️ Retrieved {len(related)} images from chunks")
                
    except Exception as e:
        logger.error(f"❌ Error while fetching related images: {e}")
    
    return related

def calculate_metadata_similarity_score(chunk_metadata, query_terms):
    """Hybrid metadata scoring combining rule-based matching with semantic embeddings."""
    score = 0.0
    query_lower = [term.lower() for term in query_terms if term]
    query_text = " ".join(query_lower).strip()

    if not chunk_metadata:
        return 0.0

    # --- Step 1: Existing rule-based heuristics (preserved for precision signals) ---
    summary = chunk_metadata.get('summary', '')
    if summary:
        summary_lower = summary.lower()
        exact_phrase_matches = 0

        for i in range(len(query_lower) - 1):
            phrase = " ".join(query_lower[i:i + 2])
            if phrase and phrase in summary_lower:
                exact_phrase_matches += 2

        for i in range(len(query_lower) - 2):
            phrase = " ".join(query_lower[i:i + 3])
            if phrase and phrase in summary_lower:
                exact_phrase_matches += 4

        if len(query_lower) > 2 and query_text and query_text in summary_lower:
            exact_phrase_matches += 10

        summary_words = summary_lower.split()
        word_matches = sum(1 for query_term in query_lower if query_term in summary_words)

        if summary_words:
            summary_score = min((exact_phrase_matches * 0.1) + (word_matches / len(summary_words) * 0.2), 1.0)
            score += summary_score * 0.5

    subtopics = chunk_metadata.get('subtopics', []) or []
    subtopic_phrase_score = 0.0
    subtopic_word_score = 0.0

    for subtopic in subtopics:
        subtopic_lower = subtopic.lower()

        for i in range(len(query_lower) - 1):
            phrase = " ".join(query_lower[i:i + 2])
            if phrase and phrase in subtopic_lower:
                subtopic_phrase_score += 3

        if query_text and query_text in subtopic_lower:
            subtopic_phrase_score += 8

        for query_term in query_lower:
            if query_term in subtopic_lower or any(word in subtopic_lower for word in query_term.split()):
                subtopic_word_score += 1

    if subtopics:
        combined_subtopic_score = min((subtopic_phrase_score * 0.15) + (subtopic_word_score / len(subtopics) * 0.1), 1.0)
        score += combined_subtopic_score * 0.25

    topics = chunk_metadata.get('topics', []) or []
    topic_matches = 0
    for topic in topics:
        lowered = topic.lower()
        for query_term in query_lower:
            if query_term in lowered or any(word in lowered for word in query_term.split()):
                topic_matches += 1
                break
    if topics:
        score += (topic_matches / len(topics)) * 0.15

    tags = chunk_metadata.get('tags', []) or []
    tag_matches = 0
    for tag in tags:
        lowered = tag.lower()
        for query_term in query_lower:
            if query_term in lowered or any(word in lowered for word in query_term.split()):
                tag_matches += 1
                break
    if tags:
        score += (tag_matches / len(tags)) * 0.1

    # --- Step 2: Semantic embedding boost for full metadata utilization ---
    normalized_query = _normalize_text_for_embedding(query_text)
    field_entries: List[Tuple[str, str]] = []
    for field in ('summary', 'topics', 'subtopics', 'tags'):
        importance = FIELD_WEIGHTS.get(field, 0.0)
        if importance <= 0:
            continue

        raw_value = chunk_metadata.get(field)
        if not raw_value:
            continue

        if field == 'summary':
            field_content = str(raw_value)
        elif isinstance(raw_value, (list, tuple, set)):
            field_content = " ".join(str(item) for item in raw_value if item)
        else:
            field_content = str(raw_value)

        normalized_field = _normalize_text_for_embedding(field_content)
        if normalized_field:
            field_entries.append((field, normalized_field))

    if normalized_query and field_entries:
        embedding_start = time.perf_counter()
        requested_texts = [normalized_query] + [entry[1] for entry in field_entries]
        embeddings_map = get_embeddings_for_texts(requested_texts)
        query_embedding = embeddings_map.get(normalized_query)

        if query_embedding:
            for field, normalized_field in field_entries:
                importance = FIELD_WEIGHTS.get(field, 0.0)
                if importance <= 0:
                    continue

                field_embedding = embeddings_map.get(normalized_field)
                if not field_embedding:
                    continue

                try:
                    cosine_sim = 1 - distance.cosine(query_embedding, field_embedding)
                except Exception:
                    continue

                if math.isnan(cosine_sim):
                    continue

                cosine_sim = max(0.0, min(1.0, cosine_sim))
                score += cosine_sim * importance

            elapsed = time.perf_counter() - embedding_start
            logger.debug(
                "Metadata embedding time: %.3fs (%d fields)",
                elapsed,
                len(field_entries),
            )

    return min(score, 1.0)

def enhance_chunks_with_metadata(
    chunks,
    query,
    chunk_registry,
    chunk_content,
    top_k=10,
    vector_scores: Optional[Dict[str, float]] = None,
):
    """Enhance chunk selection using metadata similarity scoring - WITHOUT modifying page_content"""
    query_terms = query.lower().split()
    scored_chunks = []
    
    for chunk in chunks:
        # Try to find chunk metadata using different methods
        chunk_id = None
        
        # Method 1: Direct chunk_id from metadata
        if hasattr(chunk, 'metadata') and 'chunk_id' in chunk.metadata:
            chunk_id = chunk.metadata['chunk_id']
        
        # Method 2: Try to construct chunk_id from available metadata
        elif hasattr(chunk, 'metadata'):
            source = chunk.metadata.get('source', '')
            if source:
                # Try to find matching chunk_id by source
                source_basename = os.path.basename(source)
                for cid, cmeta in chunk_registry.items():
                    rel_path = cmeta.get('rel_path', '')
                    if rel_path and os.path.basename(rel_path) == source_basename:
                        chunk_id = cid
                        break
        
        # Get metadata for this chunk
        chunk_metadata = chunk_registry.get(chunk_id, {}) if chunk_id else {}
        
        fingerprint = document_fingerprint(chunk)
        vector_similarity_score = 0.0
        if vector_scores is not None:
            vector_similarity_score = max(0.0, min(1.0, vector_scores.get(fingerprint, 0.0)))
        else:
            # Fallback heuristic when we don't have explicit scores
            vector_similarity_score = 0.35
        
        if chunk_metadata:
            metadata_score = calculate_metadata_similarity_score(chunk_metadata, query_terms)
            metadata_weight = METADATA_COMBINED_WEIGHT
            vector_weight = max(0.0, 1.0 - metadata_weight)
            combined_score = (metadata_score * metadata_weight) + (vector_similarity_score * vector_weight)
        else:
            combined_score = vector_similarity_score * max(0.5, 1.0 - (METADATA_COMBINED_WEIGHT / 2))  # Slight penalty for missing metadata
        
        # Store the chunk with its metadata but DON'T modify page_content
        scored_chunks.append((chunk, combined_score, chunk_metadata, chunk_id))
    
    # Sort by combined score
    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    
    print(f"📈 Enhanced {len(chunks)} chunks with metadata. Top scores:")
    for i, (chunk, score, metadata, chunk_id) in enumerate(scored_chunks[:3]):
        topics = metadata.get('topics', ['N/A'])[:2] if metadata else ['N/A']
        print(f"   Chunk {i+1}: Score {score:.3f}, Topics: {topics}, ID: {chunk_id}")
    
    # Return top chunks with their metadata (but original page_content intact)
    return scored_chunks[:top_k]

def build_enhanced_context_without_modifying_content(scored_chunks, chunk_content):
    """Build enhanced context focusing on page_content, summary, topics, subtopics, tags, and chunk_content"""
    context_parts = []
    sources = set()
    
    print(f"🔧 DEBUG: Building context from {len(scored_chunks)} chunks")
    
    # For highly specific queries, be much more selective with chunks
    # Check if we have a clear winner (significant score gap)
    top_score = scored_chunks[0][1] if scored_chunks else 0
    second_score = scored_chunks[1][1] if len(scored_chunks) > 1 else 0
    score_gap = top_score - second_score
    
    # If there's a clear winner (score gap > 0.2), focus primarily on the top chunk
    if score_gap > 0.2:
        max_chunks = 1  # Only use the highest-scoring chunk
        print(f"[HIGH CONFIDENCE] Using only top chunk (score gap: {score_gap:.3f})")
    elif score_gap > 0.1:
        max_chunks = 2  # Use top 2 chunks
        print(f"[MEDIUM CONFIDENCE] Using top 2 chunks (score gap: {score_gap:.3f})")
    else:
        max_chunks = 3  # Use top 3 chunks
        print(f"[LOW CONFIDENCE] Using top 3 chunks (score gap: {score_gap:.3f})")
    
    # Give MUCH more prominence to the highest-scoring chunk
    for i, (chunk, score, chunk_metadata, chunk_id) in enumerate(scored_chunks):
        print(f"🔧 DEBUG: Chunk {i+1}: ID={chunk_id}, Score={score:.3f}")
        
        # Priority 1: Use chunk_content if available (this contains the enhanced content)
        if chunk_id and chunk_id in chunk_content:
            main_content = chunk_content[chunk_id]
            print(f"🔧 DEBUG: Using chunk_content from JSON")
            print(f"🔧 DEBUG: chunk_content preview: {main_content[:150]}...")
        else:
            # Priority 2: Use page_content as fallback
            main_content = chunk.page_content
            print(f"🔧 DEBUG: Using page_content as fallback")
            print(f"🔧 DEBUG: page_content preview: {main_content[:150]}...")
        
        # Build enhanced context block using specific attributes
        enhanced_block = ""
        
        # For the TOP chunk (highest score), make it MUCH more prominent
        if i == 0:
            enhanced_block += "🔧 PRIMARY DOCUMENT CONTENT (HIGHEST RELEVANCE):\n"
            enhanced_block += "="*60 + "\n\n"
        
        if chunk_metadata:
            # Add summary if available (high priority)
            summary = chunk_metadata.get('summary', '')
            if summary and summary.strip():
                enhanced_block += f"📋 Summary: {summary}\n\n"
                print(f"🔧 DEBUG: Added summary: {summary[:100]}...")
            
            # Add topics if available
            topics = chunk_metadata.get('topics', [])
            if topics:
                enhanced_block += f"📌 Topics: {', '.join(topics)}\n"
                print(f"🔧 DEBUG: Added topics: {topics}")
            
            # Add subtopics if available
            subtopics = chunk_metadata.get('subtopics', [])
            if subtopics:
                enhanced_block += f"📌 Subtopics: {', '.join(subtopics)}\n"
                print(f"🔧 DEBUG: Added subtopics: {subtopics}")
            
            # Add tags if available
            tags = chunk_metadata.get('tags', [])
            if tags:
                enhanced_block += f"🏷️ Tags: {', '.join(tags)}\n"
                print(f"🔧 DEBUG: Added tags: {tags}")
            
            # Add separator if we have metadata
            if enhanced_block and not enhanced_block.startswith("🔧"):
                enhanced_block += "\n" + "="*40 + "\n\n"
            elif enhanced_block:
                enhanced_block += "\n"
            
            # Add source info for tracking
            rel_path = chunk_metadata.get('rel_path', '')
            if rel_path:
                sources.add(os.path.basename(rel_path))
        
        # Add the main content (chunk_content or page_content)
        enhanced_block += main_content
        
        # For the top chunk, add extra emphasis
        if i == 0:
            enhanced_block += f"\n\n{'='*60}\n🔧 THIS IS THE MOST RELEVANT CONTENT - USE THIS TO ANSWER THE QUERY\n{'='*60}\n"
        
        context_parts.append(enhanced_block)
        print(f"🔧 DEBUG: Final enhanced block preview: {enhanced_block[:200]}...")
        
        # Use adaptive chunk limit based on score confidence
        if i >= (max_chunks - 1):  # Stop after reaching max chunks
            print(f"🔧 DEBUG: Stopping at {i+1} chunks (max_chunks={max_chunks})")
            break
    
    # Join context parts with the most relevant content first
    context = "\n\n" + "="*80 + "\n\n".join(context_parts)
    
    print(f"🔧 DEBUG: Final context preview: {context[:500]}...")
    return context, sources

# ---------- BEGIN: Refactored retrieval + structured-answer pipeline ----------

import hashlib

def merge_and_dedup_retriever_results(
    retrievers: Dict[str, Any],
    query: str,
    max_candidates: int = 40,
    *,
    chunk_registry: Optional[Dict[str, Any]] = None,
):
    start_time = time.perf_counter()
    """
    Query multiple retrievers and merge results. Deduplicate by hash of page_content.
    Returns list of docs (unique) up to max_candidates.
    """
    all_docs = []
    for name in ["Base", "MMR", "Similarity"]:
        if name in retrievers:
            try:
                retriever = retrievers[name]
                # be flexible on k if retriever has search_kwargs attribute
                try:
                    k = retriever.search_kwargs.get("k", 8)
                    retriever.search_kwargs["k"] = min(max(k, 8), 20)
                except Exception:
                    pass
                docs = retriever.invoke(query) or []
                print(f"🔧 {len(docs)} docs from retriever {name}")
                all_docs.extend(docs)
            except Exception as e:
                print(f"🔧 Retriever {name} failed: {e}")
                continue

    # Optional metadata pre-filter to cut obvious mismatches early
    normalized_registry: Dict[str, Any] = {}
    if chunk_registry and isinstance(chunk_registry, dict):
        if isinstance(chunk_registry.get('chunks'), dict):
            normalized_registry = chunk_registry.get('chunks')  # type: ignore[assignment]
        else:
            normalized_registry = chunk_registry

    filtered_docs = all_docs
    query_tokens = {token for token in re.findall(r"\w+", query.lower()) if len(token) > 2}
    if normalized_registry and query_tokens:
        candidate_chunk_ids: set[str] = set()
        candidate_sources: set[str] = set()

        for cid, meta in normalized_registry.items():
            if not isinstance(meta, dict):
                continue

            field_values = []
            for field in ('tags', 'topics', 'subtopics'):
                value = meta.get(field)
                if isinstance(value, (list, tuple, set)):
                    field_values.extend(str(item).lower() for item in value if item)
                elif isinstance(value, str):
                    field_values.append(value.lower())

            if not field_values:
                continue

            combined = " ".join(field_values)
            if any(token in combined for token in query_tokens):
                candidate_chunk_ids.add(str(cid))
                rel_path = meta.get('rel_path')
                if isinstance(rel_path, str) and rel_path:
                    candidate_sources.add(os.path.basename(rel_path).lower())

        filter_enabled = bool(candidate_chunk_ids or candidate_sources)
        if filter_enabled:
            temp_docs = []
            for doc in filtered_docs:
                metadata = getattr(doc, 'metadata', {}) or {}
                chunk_id = str(metadata.get('chunk_id', '')).strip()
                if chunk_id and chunk_id in candidate_chunk_ids:
                    temp_docs.append(doc)
                    continue

                source = metadata.get('source') or metadata.get('rel_path')
                if isinstance(source, str) and source:
                    if os.path.basename(source).lower() in candidate_sources:
                        temp_docs.append(doc)
                        continue

            if temp_docs:
                print(f"🔧 Metadata pre-filter reduced docs from {len(filtered_docs)} to {len(temp_docs)}")
                filtered_docs = temp_docs
            else:
                # No matches after filtering—retain original docs to avoid empty results
                print("🔧 Metadata pre-filter found no matches; using full candidate set")

    all_docs = filtered_docs

    # Deduplicate by md5 of content
    uniq = OrderedDict()
    for doc in all_docs:
        try:
            content = getattr(doc, "page_content", "") or ""
            key = hashlib.md5(content.encode("utf-8")).hexdigest()
            if key not in uniq:
                uniq[key] = doc
        except Exception:
            # fallback: use path/metadata
            meta_key = str(getattr(doc, "metadata", {}).get("source", "")) + str(getattr(doc, "metadata", {}).get("page", ""))
            if meta_key not in uniq:
                uniq[meta_key] = doc

    # Limit candidates
    unique_docs = list(uniq.values())[:max_candidates]
    print(f"🔧 Merged and deduped docs: {len(unique_docs)}")
    logger.debug(
        "Retriever merge time: %.3fs (input=%d, unique=%d)",
        time.perf_counter() - start_time,
        len(all_docs),
        len(unique_docs),
    )
    return unique_docs


def document_fingerprint(doc: Document) -> str:
    """Build a stable fingerprint for a document chunk."""
    metadata = getattr(doc, "metadata", {}) or {}
    source = str(metadata.get("source", ""))
    page = str(metadata.get("page", ""))
    chunk_id = str(metadata.get("chunk_id", ""))
    content = (getattr(doc, "page_content", "") or "").strip()
    return hashlib.md5(f"{source}::{page}::{chunk_id}::{content}".encode("utf-8")).hexdigest()


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec_a or not vec_b:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    similarity = dot / (norm_a * norm_b)
    # Clamp to [0, 1] for stability
    return max(0.0, min(1.0, similarity))


def rerank_documents_by_similarity(
    query: str,
    docs: Sequence[Document],
    embeddings: OllamaEmbeddings,
    *,
    min_similarity: float,
    max_docs: int,
    truncate_chars: int = 2000,
) -> List[Tuple[Document, float]]:
    """Rerank documents using fresh similarity scores and filter low-signal chunks."""

    if not docs:
        return []

    try:
        query_vector = embeddings.embed_query(query)
        doc_texts = [
            (getattr(doc, "page_content", "") or "")[:truncate_chars]
            for doc in docs
        ]
        doc_vectors = embeddings.embed_documents(doc_texts)
    except Exception as exc:
        logger.warning(f"Similarity rerank failed, defaulting to original order: {exc}")
        return [(doc, 1.0) for doc in docs[:max_docs]]

    scored: List[Tuple[Document, float]] = []
    for doc, vector in zip(docs, doc_vectors):
        score = cosine_similarity(query_vector, vector)
        scored.append((doc, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    filtered = [(doc, score) for doc, score in scored if score >= min_similarity]

    if not filtered:
        logger.info(
            "Query '%s' produced %d candidates but none passed min_similarity %.2f",
            query,
            len(scored),
            min_similarity,
        )
    else:
        top_preview = [f"{document_fingerprint(doc)[:8]}:{score:.3f}" for doc, score in filtered[:5]]
        logger.debug(
            "Reranked documents for query '%s': %s", query, ", ".join(top_preview)
        )

    return filtered[:max_docs]


def ollama_rerank(
    query: str,
    documents: Sequence[str],
    *,
    model: str = RERANKER_MODEL,
    top_n: int = RERANKER_TOP_N,
    max_chars: int = 1200,
) -> List[Dict[str, Any]]:
    """
    Rerank documents using Ollama reranker model with embeddings API.
    Uses cosine similarity between query and query-passage pairs for fast scoring.
    """

    if not documents:
        return []

    safe_top_n = max(1, min(top_n, len(documents)))

    passages: List[str] = []
    for doc in documents:
        text = (doc or "").strip()
        passages.append(text[:max_chars])

    start_time = time.perf_counter()
    scores: List[float] = []

    try:
        # Get query embedding
        query_payload = {
            "model": model,
            "prompt": query
        }
        query_response = requests.post(
            f"{base_url}/api/embeddings",
            json=query_payload,
            timeout=10,
        )
        query_response.raise_for_status()
        query_embedding = query_response.json().get("embedding", [])
        
        if not query_embedding:
            raise ValueError("Failed to get query embedding")
        
        # Get embeddings for all query-passage pairs in batch
        rerank_texts = [f"Query: {query}\nPassage: {passage[:800]}" for passage in passages]
        
        for rerank_text in rerank_texts:
            try:
                payload = {
                    "model": model,
                    "prompt": rerank_text
                }
                response = requests.post(
                    f"{base_url}/api/embeddings",
                    json=payload,
                    timeout=10,
                )
                response.raise_for_status()
                passage_embedding = response.json().get("embedding", [])
                
                if passage_embedding:
                    # Calculate cosine similarity
                    score = cosine_similarity(query_embedding, passage_embedding)
                    scores.append(score)
                else:
                    scores.append(0.0)
                    
            except Exception as exc:
                logger.warning(f"Reranker failed for passage: {exc}")
                scores.append(0.0)

    except Exception as exc:
        logger.error(f"Reranker request failed: {exc}")
        # Fallback: return documents in original order with neutral scores
        scores = [0.5] * len(passages)

    elapsed = time.perf_counter() - start_time
    
    # Log results
    if scores:
        avg_score = sum(scores) / len(scores)
        top_scores = sorted(scores, reverse=True)[:3]
        logger.info(f"🔄 Reranking completed in {elapsed:.2f}s: avg={avg_score:.3f}, top_3={top_scores}")
    else:
        logger.warning(f"Reranking returned no valid scores after {elapsed:.2f}s")

    reranked = [
        {
            "index": idx,
            "score": max(0.0, min(1.0, score)),
            "doc": passages[idx],
        }
        for idx, score in enumerate(scores)
    ]

    reranked.sort(key=lambda item: item["score"], reverse=True)
    return reranked[:safe_top_n]

def select_relevant_chunks(
    scored_chunks,
    relevance_threshold=CHUNK_RELEVANCE_THRESHOLD,
    score_margin=CHUNK_SCORE_MARGIN,
    max_chunks=7,
):
    """
    Purely data-driven chunk selection:
    - Keep all chunks above relevance threshold
      OR close to the top chunk's score.
    - Stop at max_chunks for safety.
    """
    if not scored_chunks:
        return []

    top_score = scored_chunks[0][1]
    selected = []

    for chunk, score, meta, cid in scored_chunks:
        if score >= relevance_threshold or score >= top_score - score_margin:
            selected.append((chunk, score, meta, cid))
        if len(selected) >= max_chunks:
            break

    # Ensure at least 1 chunk
    if not selected:
        selected = [scored_chunks[0]]

    return selected


def build_weighted_enhanced_context(scored_chunks, chunk_content, relevance_threshold=0.55, max_total_chunks=7, query=""):
    """
    Build an enhanced context string from dynamically selected relevant chunks.
    Uses scores & thresholds instead of fixed chunk counts for purely data-driven selection.
    """
    if not scored_chunks:
        return "No specific document context available.", set()
    
    # 1) Select relevant chunks using new data-driven logic
    filtered = select_relevant_chunks(scored_chunks, relevance_threshold, score_margin=0.08, max_chunks=max_total_chunks)
    
    print(f"🔧 Data-driven selection: {len(filtered)} chunks selected from {len(scored_chunks)} candidates")
    print(f"   - Top score: {scored_chunks[0][1]:.3f}")
    print(f"   - Selected range: {filtered[0][1]:.3f} to {filtered[-1][1]:.3f}")
    print(f"   - Threshold: {relevance_threshold}, Margin: 0.08")
    
    # 2) Construct context string + sources
    context_parts = []
    sources = set()
    
    for idx, (chunk, score, chunk_metadata, chunk_id) in enumerate(filtered):
        # Prefer chunk_content summary if present
        if chunk_id and chunk_id in chunk_content and chunk_content[chunk_id].strip():
            main_content = chunk_content[chunk_id]
            content_source = "chunk_content"
        else:
            main_content = chunk.page_content or ""
            content_source = "page_content"

        # Weight assignment based on position
        if idx == 0:
            max_chars = int(2500 * 0.6)  # 60%
            header = "🔧 PRIMARY DOCUMENT (HIGHEST RELEVANCE)"
            emphasis = "="*60
        elif idx <= 2:
            max_chars = int(2500 * 0.3)  # 30%
            header = f"🔧 SECONDARY DOCUMENT {idx+1}"
            emphasis = "-"*40
        else:
            max_chars = int(2500 * 0.1)  # 10%
            header = f"🔧 BACKGROUND DOCUMENT {idx+1}"
            emphasis = "-"*30

        snippet = main_content.strip()[:max_chars]
        
        block_parts = [f"{header}\n{emphasis}"]
        
        # Metadata section
        if chunk_metadata:
            if chunk_metadata.get("summary"):
                block_parts.append(f"📋 Summary: {chunk_metadata.get("summary")}")
            if chunk_metadata.get("topics"):
                block_parts.append(f"📌 Topics: {', '.join(chunk_metadata.get("topics"))}")
            if chunk_metadata.get("subtopics"):
                block_parts.append(f"📌 Subtopics: {chunk_metadata.get("subtopics")}")
            if chunk_metadata.get("tags"):
                block_parts.append(f"🏷️ Tags: {chunk_metadata.get("tags")}")

            rel_path = chunk_metadata.get('rel_path', '')
            if rel_path:
                sources.add(os.path.basename(rel_path))
        
        # Add the main content
        block_parts.append(f"Score: {score:.3f} | Source: {content_source}")
        block_parts.append(snippet)
        
        # Combine parts
        context_parts.append("\n\n".join(block_parts))
    
    context = "\n\n" + ("\n\n" + ("="*80) + "\n\n").join(context_parts)
    print(f"🔧 Built weighted context from {len(filtered)} chunks using data-driven selection")
    return context, sources

def get_role_template(user_role):
    """Get role template for consistent formatting"""
    role_templates = {
        "Admin": {
            "system_context": "You are an expert Siemens Siveillance Control Pro Administrator assistant.",
            "focus": "administrative tasks, user management, security, and system configuration"
        },
        "Operator": {
            "system_context": "You are an expert Siemens Siveillance Control Pro Operator assistant.", 
            "focus": "daily operations, monitoring, alarm management, and emergency response procedures"
        },
        "Commissioning Engineer": {
            "system_context": "You are an expert Siemens Siveillance Control Pro Commissioning Engineer assistant.",
            "focus": "system setup, configuration, testing, and technical implementation"
        },
        "Generic User": {
            "system_context": "You are an expert Siemens Siveillance Control Pro assistant.",
            "focus": "comprehensive guidance appropriate for the user's technical level"
        }
    }
    return role_templates.get(user_role, role_templates["Generic User"])

def ensure_structured_answer(answer_text, query, model, is_code_query=False, max_attempts=1):
    """
    Ensure final answer contains Purpose, Steps, and Verification sections.
    If missing, re-invoke model with a rewrite prompt to enforce structure.
    """
    # quick check for section headings or words
    lower = answer_text.lower()
    has_purpose = "purpose" in lower or "role" in lower or "why" in lower
    has_steps = "step" in lower or "procedure" in lower or "steps:" in lower
    has_verif = "verify" in lower or "verification" in lower or "check" in lower or "confirm" in lower

    if has_purpose and has_steps and has_verif:
        return answer_text  # already structured

    print(f"🔧 Answer missing structure - attempting rewrite...")
    
    # build rewrite prompt
    rewrite_prompt = f"""
You are a concise Siemens Siveillance Control Pro assistant. The user asked: "{query}"

The current answer is:
{answer_text}

Rewrite the answer in the following strict format with clear headers and short bullet points:

Purpose:
- <one-two sentences explaining why this is needed>

Steps:
1. <step-by-step numbered instructions, include any important parameters, file paths, or verification commands>

Verification:
- <how to confirm it worked; what logs/URLs/GUI to check; possible pitfalls>

Keep it short and precise. Do NOT add unrelated information.
Only return the rewritten answer.
"""
    try:
        response = model.invoke(rewrite_prompt)
        cleaned = str(response).strip()
        print(f"🔧 Successfully restructured answer")
        return cleaned
    except Exception as e:        
        print(f"🔧 Failed to rewrite for structure: {e}")
        return answer_text

# ---------- BEGIN: Citation Processing Functions ----------

def build_numbered_context_with_citations(docs):
    """Build numbered context for citations and collect citation metadata"""
    citations = []
    numbered_context_parts = []
    
    for i, doc in enumerate(docs):
        # Extract source and page info from correct metadata fields
        source = doc.metadata.get('source', None) or doc.metadata.get('rel_path', 'Unknown')
        if source != 'Unknown':
            source = os.path.basename(source)  # Get just filename
        
        page = doc.metadata.get('page', None) or doc.metadata.get('page_number', 'N/A')
        
        # Create numbered context entry
        context_entry = f"[{i+1}] {doc.page_content} (Source: {source}, Page: {page})"
        numbered_context_parts.append(context_entry)
        
        # Create citation metadata with much larger snippet (1000 chars instead of 200)
        snippet = doc.page_content[:1000] + "..." if len(doc.page_content) > 1000 else doc.page_content
        citations.append({
            "id": i+1,
            "snippet": snippet,
            "source": source,
            "page": page
        })
    
    numbered_context = "\n\n".join(numbered_context_parts)
    return numbered_context, citations

def convert_response_to_html_citations(response_text, citations):
    """Convert [n] references to HTML citation tags with proper span format"""
    def replace_citation(match):
        cit_id = int(match.group(1))
        if 1 <= cit_id <= len(citations):
            cit = citations[cit_id - 1]
            # Use span format with proper data attributes
            snippet = html.escape(cit.get("snippet", ""))
            escaped_snippet = html.escape(snippet)
            escaped_source = html.escape(cit.get("source") or "Unknown")
            page_info = cit.get("page", "")
            escaped_page = html.escape(str(page_info)) if page_info else ""
            return (
                f'<span class="citation" '
                f'data-snippet="{escaped_snippet}" '
                f'data-source="{escaped_source}" '
                f'data-page="{escaped_page}" '
                f'tabindex="0" '
                f'role="button" '
                f'aria-label="Citation {cit_id}: {escaped_source}"'
                f'>[{cit_id}]</span>'
            )
        return match.group(0)

    html_response = re.sub(r'\[(\d+)\]', replace_citation, response_text)
    # Debug logging to check the generated HTML
    print(f"Generated HTML with citations: {html_response}")
    return html_response




def add_sources_list(html_response, citations, server_ip="localhost", port="5001"):
    """Add sources list with download links at the end of response"""
    if citations:
        # Create unique sources with download links - deduplicate by source filename only
        unique_sources = []
        seen_source_files = set()
        
        for cit in citations:
            source_filename = cit['source']
            if source_filename not in seen_source_files and source_filename != 'Unknown':
                seen_source_files.add(source_filename)
                # Create download link
                download_url = f"http://{server_ip}:{port}/download_document/{source_filename}"
                source_with_link = f"[{source_filename}]({download_url}) 📥"
                unique_sources.append(source_with_link)
        
        sources_list = "\n\n📥 **Download Sources:**\n" + "\n".join(f"- {source}" for source in unique_sources)
        html_response += sources_list
    return html_response

# ---------- END: Citation Processing Functions ----------

def retrieve_and_answer_with_memory(vector_db, query, user_id, session_id=None, chat_id=None):
    """
    Enhanced retrieval with:
    - merging retriever outputs for diversity
    - metadata-enhancement and weighted context building  
    - uniform answer format enforcement (Purpose->Steps->Verification)
    """
    try:
        # Load metadata registries
        chunk_registry, chunk_content = load_metadata_registries()

        # Get or create message history for this user/session
        if chat_id and session_id:
            message_history = load_existing_chat_into_history(user_id, chat_id, session_id)
        else:
            message_history = get_or_create_message_history(user_id, session_id)

        # SELECT PRIMARY MODEL (single path)
        model, _ = get_appropriate_model(query)
        print(f"\n--- ENHANCED RETRIEVAL USING: {llm_model} ---")
        
        print(f"📊 Loaded metadata: {len(chunk_registry)} chunks, {len(chunk_content)} content entries")

        # Setup retrievers
        retrievers = setup_retrievers(vector_db, model)

        # Merge and dedup results from multiple retrievers
        raw_docs = merge_and_dedup_retriever_results(
            retrievers,
            query,
            max_candidates=40,
            chunk_registry=chunk_registry,
        )
        if not raw_docs:
            print("🔧 No docs retrieved after merging retrievers.")
            context = "No specific document context available."
            sources = set()
        else:
            # Apply metadata-enhanced scoring
            scored_chunks = enhance_chunks_with_metadata(raw_docs, query, chunk_registry, chunk_content, top_k=20)
            if scored_chunks and ENABLE_CROSS_ENCODER_RERANKING:
                rerank_texts = []
                for chunk, _, meta, cid in scored_chunks:
                    if cid and cid in chunk_content and chunk_content[cid].strip():
                        rerank_texts.append(chunk_content[cid])
                    else:
                        rerank_texts.append(getattr(chunk, 'page_content', '') or '')

                reranked = ollama_rerank(
                    query,
                    rerank_texts,
                    model=RERANKER_MODEL,
                    top_n=min(RERANKER_TOP_N, len(rerank_texts)),
                )

                if reranked:
                    ordered_indices = [entry['index'] for entry in reranked]
                    seen_indices = set(ordered_indices)
                    reordered = [scored_chunks[i] for i in ordered_indices]
                    reordered.extend(
                        scored_chunks[i]
                        for i in range(len(scored_chunks))
                        if i not in seen_indices
                    )
                    scored_chunks = reordered
                    print(f"🔧 Cross-encoder reranker applied; top score {reranked[0]['score']:.3f}")
            elif scored_chunks:
                print("⚡ Cross-encoder reranking disabled; using metadata scores only.")

            print(f"🔧 After metadata-enhancement selected {len(scored_chunks)} chunks")
            # Build a weighted context up to top N chunks
            context, sources = build_weighted_enhanced_context(
                scored_chunks,
                chunk_content,
                relevance_threshold=0.55,
                max_total_chunks=7,
                query=query,
            )

        # Use default role since this function doesn't support explicit role selection
        user_role = "Operator"  # Default role for backward compatibility
        print(f"🔧 Using default role: {user_role}")

        # Create structured prompt - ALWAYS enforce the 3-part answer format
        role_template = get_role_template(user_role)
        system_context = role_template["system_context"]
        focus_area = role_template["focus"]

        # Standard structured prompt for every response
        full_prompt = f"""{system_context}

Focus areas: {focus_area}

DOCUMENT CONTEXT:
{context}

CURRENT QUESTION: {query}

INSTRUCTIONS (MUST FOLLOW):
1) Provide a concise, standalone answer in EXACTLY this structure with clear headings:

Purpose:
- (1-2 sentences explaining why this is needed/important)

Steps:
1. (Detailed numbered steps with specific parameters, paths, commands)
2. (Include any important configuration values or settings)
3. (Mention any prerequisites or dependencies)

Verification:
- (How to confirm it worked - what to check, common issues, success indicators)

2) Keep the answer factual and draw only from the DOCUMENT CONTEXT above.
3) If insufficient info available, state this clearly and provide best available guidance.
4) Focus on {focus_area}.

Return only the structured answer (do NOT include internal reasoning).
"""

        # Invoke model once
        print(f"🔧 Generating structured response for {user_role}")
        raw_response = model.invoke(full_prompt)
        answer = str(raw_response).strip()

        # Self-check structure and attempt auto-rewrite if missing sections
        answer_checked = ensure_structured_answer(answer, query, model, max_attempts=1)
        if sources and "Sources:" not in answer_checked:
            server_ip = "localhost"
            answer_checked += format_sources_with_download_links(sources, server_ip, "5001")

        # Post-process: add to history and limit history size
        message_history.add_user_message(query)
        message_history.add_ai_message(answer_checked)
        if len(message_history.messages) > MAX_MEMORY_MESSAGES * 2:
            message_history.messages = message_history.messages[-MAX_MEMORY_MESSAGES * 2:]

        print(f"--- END OF ENHANCED RETRIEVAL ---\n")
        return answer_checked

    except Exception as e:
        print(f"🔧 Error in enhanced retrieval pipeline: {e}")
        # Fallback to original simpler method if available
        try:
            return retrieve_and_answer_with_best_retriever(vector_db, query, [])
        except Exception as e2:
            return f"Unable to answer due to error: {e}; fallback also failed: {e2}"

# ---------- END: Refactored retrieval + structured-answer pipeline ----------

def retrieve_and_answer_with_memory_citations(vector_db, query, user_id, session_id=None, chat_id=None):
    """
    Enhanced retrieval with inline citations support
    """
    try:
        # Load metadata registries
        chunk_registry, chunk_content = load_metadata_registries()

        # Get or create message history for this user/session
        if chat_id and session_id:
            message_history = load_existing_chat_into_history(user_id, chat_id, session_id)
        else:
            message_history = get_or_create_message_history(user_id, session_id)

        model = llm
        print(f"\n--- ENHANCED RETRIEVAL WITH CITATIONS USING: {llm_model} ---")

        print(f"📊 Loaded metadata: {len(chunk_registry)} chunks, {len(chunk_content)} content entries")

        # Setup retrievers
        retrievers = setup_retrievers(vector_db, model)

        # Merge and dedup results from multiple retrievers
        raw_docs = merge_and_dedup_retriever_results(
            retrievers,
            query,
            max_candidates=40,
            chunk_registry=chunk_registry,
        )
        if not raw_docs:
            print("🔧 No docs retrieved after merging retrievers.")
            return QUERY_GUARD_BASE_REFUSAL

        ranked_docs = rerank_documents_by_similarity(
            query,
            raw_docs,
            embed,
            min_similarity=MIN_DOC_SIMILARITY,
            max_docs=MAX_RETRIEVAL_DOCS,
        )

        if not ranked_docs:
            print("🔧 All retrieved docs dropped after similarity filtering.")
            return QUERY_GUARD_BASE_REFUSAL

        score_map = {document_fingerprint(doc): score for doc, score in ranked_docs}
        filtered_docs = [doc for doc, _ in ranked_docs]
        top_k = max(1, min(len(filtered_docs), 8))
        
        # Apply metadata-enhanced scoring
        scored_chunks = enhance_chunks_with_metadata(
            filtered_docs,
            query,
            chunk_registry,
            chunk_content,
            top_k=top_k,
            vector_scores=score_map,
        )
        if scored_chunks and ENABLE_CROSS_ENCODER_RERANKING:
            rerank_texts = []
            for chunk, _, meta, cid in scored_chunks:
                if cid and cid in chunk_content and chunk_content[cid].strip():
                    rerank_texts.append(chunk_content[cid])
                else:
                    rerank_texts.append(getattr(chunk, 'page_content', '') or '')

            reranked = ollama_rerank(
                query,
                rerank_texts,
                model=RERANKER_MODEL,
                top_n=min(RERANKER_TOP_N, len(rerank_texts)),
            )

            if reranked:
                ordered_indices = [entry['index'] for entry in reranked]
                seen_indices = set(ordered_indices)
                reordered = [scored_chunks[i] for i in ordered_indices]
                reordered.extend(
                    scored_chunks[i]
                    for i in range(len(scored_chunks))
                    if i not in seen_indices
                )
                scored_chunks = reordered
                print(f"🔧 Cross-encoder reranker applied; top score {reranked[0]['score']:.3f}")
        elif scored_chunks:
            print("⚡ Cross-encoder reranking disabled; using metadata scores only.")
        print(f"🔧 After metadata-enhancement selected {len(scored_chunks)} chunks")
        
        # Extract top documents for citations
        top_docs = [chunk for chunk, score, meta, cid in scored_chunks[:8]]

        # Build numbered context and collect citations
        numbered_context, citations = build_numbered_context_with_citations(top_docs)

        # Use default role since this function doesn't support explicit role selection
        user_role = "Operator"  # Default role for backward compatibility
        print(f"🔧 Using default role: {user_role}")

        # Create structured prompt with citation instructions
        role_template = get_role_template(user_role)
        system_context = role_template["system_context"]
        focus_area = role_template["focus"]

        full_prompt = f"""{system_context}

Focus areas: {focus_area}

DOCUMENT CONTEXT:
{numbered_context}

CURRENT QUESTION: {query}

INSTRUCTIONS (MUST FOLLOW):
1) Provide a concise, standalone answer in EXACTLY this structure with clear headings:

Purpose:
- (1-2 sentences explaining why this is needed/important)

Steps:
1. (Detailed numbered steps with specific parameters, paths, commands)
2. (Include any important configuration values or settings)
3. (Mention any prerequisites or dependencies)

Verification:
- (How to confirm it worked - what to check, common issues, success indicators)

2) CITATION REQUIREMENTS:
- Use [1], [2], [3] etc. to cite sources after key statements
- Each number corresponds to the numbered sources in the context above
- Cite sources for important facts, procedures, and technical details
- Do not include download links in your response

3) Keep the answer factual and draw only from the DOCUMENT CONTEXT above.
4) If insufficient info available, state this clearly and provide best available guidance.
5) Focus on {focus_area}.

Return only the structured answer with proper citations (do NOT include internal reasoning)."""

        # Invoke model once
        print(f"🔧 Generating structured response with citations for {user_role}")
        raw_response = model.invoke(full_prompt)
        answer = str(raw_response).strip()

        # Convert [n] references to HTML citations
        html_response = convert_response_to_html_citations(answer, citations)
        
        # Add sources list with download links using configured server IP
        final_response = add_sources_list(html_response, citations, server_ip, "5001")

        # Post-process: add to history and limit history size
        message_history.add_user_message(query)
        message_history.add_ai_message(final_response)
        if len(message_history.messages) > MAX_MEMORY_MESSAGES * 2:
            message_history.messages = message_history.messages[-MAX_MEMORY_MESSAGES * 2:]

        print(f"--- END OF ENHANCED RETRIEVAL WITH CITATIONS ---\n")
        return final_response

    except Exception as e:
        print(f"🔧 Error in enhanced retrieval pipeline with citations: {e}")
        # Fallback to original method
        try:
            return retrieve_and_answer_with_memory(vector_db, query, user_id, session_id, chat_id)
        except Exception as e2:
            return f"Unable to answer due to error: {e}; fallback also failed: {e2}"

def retrieve_and_answer_with_memory_citations_explicit_role(vector_db, query, user_id, explicit_role, session_id=None, chat_id=None):
    """
    Enhanced retrieval with inline citations support using explicit role (no inference)
    """
    try:
        # Load metadata registries
        chunk_registry, chunk_content = load_metadata_registries()

        # Get or create message history for this user/session
        if chat_id and session_id:
            message_history = load_existing_chat_into_history(user_id, chat_id, session_id)
        else:
            message_history = get_or_create_message_history(user_id, session_id)

        # SELECT PRIMARY MODEL (single path)
        model = llm
        print(f"\n--- ENHANCED RETRIEVAL WITH CITATIONS USING: {llm_model} ---")
        print(f"🔧 Using EXPLICIT role: {explicit_role} (no inference)")

        print(f"📊 Loaded metadata: {len(chunk_registry)} chunks, {len(chunk_content)} content entries")

        # Setup retrievers
        retrievers = setup_retrievers(vector_db, model)

        # Merge and dedup results from multiple retrievers
        raw_docs = merge_and_dedup_retriever_results(
            retrievers,
            query,
            max_candidates=40,
            chunk_registry=chunk_registry,
        )
        if not raw_docs:
            print("🔧 No docs retrieved after merging retrievers.")
            return "No specific document context available to answer your question."

        # Apply metadata-enhanced scoring
        scored_chunks = enhance_chunks_with_metadata(
            raw_docs,
            query,
            chunk_registry,
            chunk_content,
            top_k=8,
        )
        if scored_chunks and ENABLE_CROSS_ENCODER_RERANKING:
            rerank_texts = []
            for chunk, _, meta, cid in scored_chunks:
                if cid and cid in chunk_content and chunk_content[cid].strip():
                    rerank_texts.append(chunk_content[cid])
                else:
                    rerank_texts.append(getattr(chunk, 'page_content', '') or '')

            reranked = ollama_rerank(
                query,
                rerank_texts,
                model=RERANKER_MODEL,
                top_n=min(RERANKER_TOP_N, len(rerank_texts)),
            )

            if reranked:
                ordered_indices = [entry['index'] for entry in reranked]
                seen_indices = set(ordered_indices)
                reordered = [scored_chunks[i] for i in ordered_indices]
                reordered.extend(
                    scored_chunks[i]
                    for i in range(len(scored_chunks))
                    if i not in seen_indices
                )
                scored_chunks = reordered
                print(f"🔧 Cross-encoder reranker applied; top score {reranked[0]['score']:.3f}")
        elif scored_chunks:
            print("⚡ Cross-encoder reranking disabled; using metadata scores only.")

        print(f"🔧 After metadata-enhancement selected {len(scored_chunks)} chunks")

        # 🆕 Fetch related images from chunks and store in thread-local storage
        retrieved_images = fetch_related_images(scored_chunks, inline_base64=False)
        if retrieved_images:
            print(f"🖼️ Retrieved {len(retrieved_images)} images from chunks")
            set_retrieved_images(retrieved_images)
        else:
            print("🖼️ No images found in retrieved chunks")

        # Extract top documents for citations
        top_docs = [chunk for chunk, score, meta, cid in scored_chunks[:8]]

        # Build numbered context and collect citations
        numbered_context, citations = build_numbered_context_with_citations(top_docs)

        # Create structured prompt with citation instructions using EXPLICIT role
        role_template = get_role_template(explicit_role)  # Use explicit role
        system_context = role_template["system_context"]
        focus_area = role_template["focus"]

        full_prompt = f"""{system_context}

Focus areas: {focus_area}

DOCUMENT CONTEXT:
{numbered_context}

CURRENT QUESTION: {query}

INSTRUCTIONS (MUST FOLLOW):
1) Provide a concise, standalone answer using PROPER MARKDOWN FORMATTING:

FORMATTING REQUIREMENTS (CRITICAL):
- Start with a main ## Heading for the topic - ADD A RELEVANT EMOJI at the end of the heading (e.g., "## Login to Webclient 🌐")
- Use ## for major sections (Purpose, Steps, Verification, Prerequisites) - NO emojis on these section headings
- Add ONE blank line before and after each heading
- Add ONE blank line before and after lists
- Use numbered lists for sequential steps: "1. **Step Name:** Description"
- Use bullet lists with "- " for features or points
- For sub-points under numbered items: add EXACTLY 3 spaces before the dash: "   - Sub-point"
- For nested sub-points: add EXACTLY 6 spaces before the dash: "      - Nested item"
- Format URLs and technical values in backticks: `http://example.com`
- Use **bold** for critical information and step names
- Keep paragraphs short (2-3 lines maximum)
- Add horizontal rules --- between major sections

EMOJI USAGE (REQUIRED):
- Add ONE relevant emoji at the END of the main topic heading (after the title text, on the SAME line)
- The main heading MUST start with ## followed by the topic title and emoji: "## Topic Title 🌐"
- Use contextually relevant emojis THROUGHOUT the response body to make it more engaging
- Add emojis after key actions, features, or important points in the content
- Choose contextually appropriate emojis: 🌐 for web/network, 🔧 for configuration, 📊 for reports, 🚨 for alarms, 🔐 for security, 📝 for documentation, ⚙️ for settings, 🏢 for buildings/areas, 👤 for users, 🔑 for access control, ✅ for success, ⚠️ for warnings, 🖱️ for mouse/clicks, ⌨️ for keyboard, 📁 for files/folders, 🗺️ for maps/areas, 🔍 for search/check
- Do NOT add emojis to section headings (Purpose, Steps, Verification) - only in the main heading
- Examples: "Click on **Create** ✨", "Use the left mouse button 🖱️", "The new area appears ✅", "Ensure correct settings ⚙️"
- CORRECT main heading: "## Configure Network Settings 🌐"
- WRONG: "Configure Network Settings 🌐" (missing ##)

RESPONSE STRUCTURE TEMPLATE (START YOUR RESPONSE WITH THIS):

## [Your Topic Title] [Emoji]

## Purpose

[1-2 sentences explaining why this is needed/important]

---

## Steps

1. **Step Name:** Detailed description with specific parameters, paths, or commands
    - Sub-point detail (3 spaces before dash)
    - Another sub-point (3 spaces before dash)
        - Nested detail if needed (6 spaces before dash)

2. **Another Step:** Include configuration values like `parameter=value`
    - Sub-point detail (3 spaces before dash)
    - Another detail (3 spaces)

3. **Final Step:** Mention prerequisites or dependencies

---

## Verification

**Success Indicators:**
- Check point one
- Check point two

**Common Issues:**
- Issue description and solution
    - Solution detail (3 spaces)
- Another issue and fix

2) CITATION REQUIREMENTS:
- Use [1], [2], [3] etc. to cite sources after key statements
- Each number corresponds to the numbered sources in the context above
- Cite sources for important facts, procedures, and technical details
- Do not include download links in your response

3) Keep the answer factual and draw only from the DOCUMENT CONTEXT above.
4) If insufficient info available, state this clearly and provide best available guidance.
5) Focus on {focus_area}.

Return only the structured markdown-formatted answer with proper citations (do NOT include internal reasoning)."""

        # Invoke model once
        print(f"🔧 Generating structured response with citations for EXPLICIT role: {explicit_role}")
        raw_response = model.invoke(full_prompt)
        answer = str(raw_response).strip()

        # Convert [n] references to HTML citations
        html_response = convert_response_to_html_citations(answer, citations)

        # Add sources list with download links using configured server IP
        final_response = add_sources_list(html_response, citations, server_ip, "5001")

        # Post-process: add to history and limit history size
        message_history.add_user_message(query)
        message_history.add_ai_message(final_response)
        if len(message_history.messages) > MAX_MEMORY_MESSAGES * 2:
            message_history.messages = message_history.messages[-MAX_MEMORY_MESSAGES * 2:]

        print(f"--- END OF ENHANCED RETRIEVAL WITH CITATIONS FOR EXPLICIT ROLE: {explicit_role} ---\n")
        return final_response

    except Exception as e:
        print(f"🔧 Error in enhanced retrieval pipeline with citations: {e}")
        # Fallback to original method but with explicit role
        try:
            return retrieve_and_answer_with_memory_explicit_role(vector_db, query, user_id, explicit_role, session_id, chat_id)
        except Exception as e2:
            return f"Unable to answer due to error: {e}; fallback also failed: {e2}"

def retrieve_and_answer_with_memory_citations_explicit_role_streaming(vector_db, query, user_id, explicit_role, session_id=None, chat_id=None):
    """
    Enhanced retrieval with inline citations support using explicit role - STREAMING VERSION
    Yields tokens from the LLM in real-time instead of blocking until complete response
    
    NOTE: This is a GENERATOR function. It yields status messages during retrieval/reranking,
    then yields LLM tokens in real-time. The endpoint should consume these yields immediately.
    """
    try:
        # Load metadata registries
        chunk_registry, chunk_content = load_metadata_registries()

        # Get or create message history for this user/session
        if chat_id and session_id:
            message_history = load_existing_chat_into_history(user_id, chat_id, session_id)
        else:
            message_history = get_or_create_message_history(user_id, session_id)

        # SELECT PRIMARY MODEL (single path)
        model, _ = get_appropriate_model(query)
        model_name = getattr(model, "model", type(model).__name__)

        print(f"\n--- STREAMING ENHANCED RETRIEVAL WITH CITATIONS USING: {model_name} ---")
        print(f"🔧 Using EXPLICIT role: {explicit_role} (no inference)")

        print(f"📊 Loaded metadata: {len(chunk_registry)} chunks, {len(chunk_content)} content entries")

        # Setup retrievers
        retrievers = setup_retrievers(vector_db, model)

        # Merge and dedup results from multiple retrievers
        raw_docs = merge_and_dedup_retriever_results(
            retrievers,
            query,
            max_candidates=40,
            chunk_registry=chunk_registry,
        )
        if not raw_docs:
            print("🔧 No docs retrieved after merging retrievers.")
            yield "No specific document context available to answer your question."
            return
        
        # Apply metadata-enhanced scoring
        scored_chunks = enhance_chunks_with_metadata(
            raw_docs,
            query,
            chunk_registry,
            chunk_content,
            top_k=8,
        )
        if scored_chunks and ENABLE_CROSS_ENCODER_RERANKING:
            rerank_texts = []
            for chunk, _, meta, cid in scored_chunks:
                if cid and cid in chunk_content and chunk_content[cid].strip():
                    rerank_texts.append(chunk_content[cid])
                else:
                    rerank_texts.append(getattr(chunk, 'page_content', '') or '')

            reranked = ollama_rerank(
                query,
                rerank_texts,
                model=RERANKER_MODEL,
                top_n=min(RERANKER_TOP_N, len(rerank_texts)),
            )

            if reranked:
                ordered_indices = [entry['index'] for entry in reranked]
                seen_indices = set(ordered_indices)
                reordered = [scored_chunks[i] for i in ordered_indices]
                reordered.extend(
                    scored_chunks[i]
                    for i in range(len(scored_chunks))
                    if i not in seen_indices
                )
                scored_chunks = reordered
                print(f"🔧 Cross-encoder reranker applied; top score {reranked[0]['score']:.3f}")
        elif scored_chunks:
            print("⚡ Cross-encoder reranking disabled; using metadata scores only.")

        print(f"🔧 After metadata-enhancement selected {len(scored_chunks)} chunks")
        
        # 🆕 Fetch related images from chunks and store in thread-local storage
        retrieved_images = fetch_related_images(scored_chunks, inline_base64=False)
        if retrieved_images:
            print(f"🖼️ Retrieved {len(retrieved_images)} images from chunks")
            set_retrieved_images(retrieved_images)
        else:
            print("🖼️ No images found in retrieved chunks")
        
        # Extract top documents for citations
        top_docs = [chunk for chunk, score, meta, cid in scored_chunks[:8]]
        
        # Build numbered context and collect citations
        numbered_context, citations = build_numbered_context_with_citations(top_docs)

        # Create structured prompt with citation instructions using EXPLICIT role
        role_template = get_role_template(explicit_role)  # Use explicit role
        system_context = role_template["system_context"]
        focus_area = role_template["focus"]

        full_prompt = f"""{system_context}

Focus areas: {focus_area}

DOCUMENT CONTEXT:
{numbered_context}

CURRENT QUESTION: {query}

INSTRUCTIONS (MUST FOLLOW):
1) Provide a concise, standalone answer using PROPER MARKDOWN FORMATTING:

FORMATTING REQUIREMENTS (CRITICAL):
- Start with a main ## Heading for the topic - ADD A RELEVANT EMOJI at the end of the heading (e.g., "## Login to Webclient 🌐")
- Use ## for major sections (Purpose, Steps, Verification, Prerequisites) - NO emojis on these section headings
- Add ONE blank line before and after each heading
- Add ONE blank line before and after lists
- Use numbered lists for sequential steps: "1. **Step Name:** Description"
- Use bullet lists with "- " for features or points
- For sub-points under numbered items: add EXACTLY 3 spaces before the dash: "   - Sub-point"
- For nested sub-points: add EXACTLY 6 spaces before the dash: "      - Nested item"
- Format URLs and technical values in backticks: `http://example.com`
- Use **bold** for critical information and step names
- Keep paragraphs short (2-3 lines maximum)
- Add horizontal rules --- between major sections

EMOJI USAGE (REQUIRED):
- Add ONE relevant emoji at the END of the main topic heading (after the title text, on the SAME line)
- The main heading MUST start with ## followed by the topic title and emoji: "## Topic Title 🌐"
- Use contextually relevant emojis THROUGHOUT the response body to make it more engaging
- Add emojis after key actions, features, or important points in the content
- Choose contextually appropriate emojis: 🌐 for web/network, 🔧 for configuration, 📊 for reports, 🚨 for alarms, 🔐 for security, 📝 for documentation, ⚙️ for settings, 🏢 for buildings/areas, 👤 for users, 🔑 for access control, ✅ for success, ⚠️ for warnings, 🖱️ for mouse/clicks, ⌨️ for keyboard, 📁 for files/folders, 🗺️ for maps/areas, 🔍 for search/check
- Do NOT add emojis to section headings (Purpose, Steps, Verification) - only in the main heading
- Examples: "Click on **Create** ✨", "Use the left mouse button 🖱️", "The new area appears ✅", "Ensure correct settings ⚙️"
- CORRECT main heading: "## Configure Network Settings 🌐"
- WRONG: "Configure Network Settings 🌐" (missing ##)

RESPONSE STRUCTURE TEMPLATE (START YOUR RESPONSE WITH THIS):

## [Your Topic Title] [Emoji]

## Purpose

[1-2 sentences explaining why this is needed/important]

---

## Steps

1. **Step Name:** Detailed description with specific parameters, paths, or commands
   - Sub-point detail (3 spaces before dash)
   - Another sub-point (3 spaces before dash)
      - Nested detail if needed (6 spaces before dash)

2. **Another Step:** Include configuration values like `parameter=value`
   - Sub-point detail (3 spaces before dash)
   - Another detail (3 spaces)

3. **Final Step:** Mention prerequisites or dependencies

---

## Verification

**Success Indicators:**
- Check point one
- Check point two

**Common Issues:**
- Issue description and solution
   - Solution detail (3 spaces)
- Another issue and fix

2) CITATION REQUIREMENTS:
- Use [1], [2], [3] etc. to cite sources after key statements
- Each number corresponds to the numbered sources in the context above
- Cite sources for important facts, procedures, and technical details
- Do not include download links in your response

3) Keep the answer factual and draw only from the DOCUMENT CONTEXT above.
4) If insufficient info available, state this clearly and provide best available guidance.
5) Focus on {focus_area}.

Return only the structured markdown-formatted answer with proper citations (do NOT include internal reasoning)."""

        # Stream tokens from model in real-time
        print(f"🔧 Streaming structured response with citations for EXPLICIT role: {explicit_role}")
        
        # Collect the full answer while streaming for post-processing
        answer_chunks = []
        
        # Use direct Ollama API for more reliable streaming (bypasses LangChain buffering)
        # The LangChain wrapper may have internal buffering that delays token delivery
        import requests
        
        try:
            # Prepare Ollama API request
            ollama_url = f"{base_url}/api/generate"
            ollama_payload = {
                "model": llm_model,
                "prompt": full_prompt,
                "stream": True,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                    "num_ctx": 4096  # Context window size
                }
            }
            
            print(f"🔧 Sending streaming request to Ollama API: {ollama_url}")
            print(f"🔧 Model: {ollama_payload['model']}, Temperature: {ollama_payload['options']['temperature']}")
            
            # Make streaming request to Ollama API
            with requests.post(ollama_url, json=ollama_payload, stream=True, timeout=120) as response:
                response.raise_for_status()
                
                # Stream tokens line by line (Ollama returns JSONL format)
                for line in response.iter_lines():
                    if line:
                        try:
                            chunk_data = json.loads(line)
                            # Ollama API returns {"response": "token_text", "done": false/true}
                            if "response" in chunk_data:
                                chunk_text = chunk_data["response"]
                                if chunk_text:  # Only yield non-empty tokens
                                    answer_chunks.append(chunk_text)
                                    yield chunk_text
                            
                            # Check if streaming is complete
                            if chunk_data.get("done", False):
                                print(f"🔧 Streaming complete. Total chunks: {len(answer_chunks)}")
                                break
                        except json.JSONDecodeError as je:
                            print(f"⚠️ Failed to parse Ollama response line: {line[:100]}")
                            continue
        
        except requests.exceptions.RequestException as req_err:
            print(f"❌ Ollama API request failed: {req_err}")
            # Fallback to LangChain wrapper if direct API fails
            print(f"🔧 Falling back to LangChain streaming wrapper...")
            for chunk in model.stream(full_prompt):
                chunk_text = chunk.text if hasattr(chunk, 'text') else str(chunk)
                answer_chunks.append(chunk_text)
                yield chunk_text
        
        # Combine all chunks for post-processing
        answer = ''.join(answer_chunks).strip()

        # Store the complete answer with citations for history
        html_response = convert_response_to_html_citations(answer, citations)
        final_response = add_sources_list(html_response, citations, server_ip, "5001")

        # Post-process: add to history and limit history size
        message_history.add_user_message(query)
        message_history.add_ai_message(final_response)
        if len(message_history.messages) > MAX_MEMORY_MESSAGES * 2:
            message_history.messages = message_history.messages[-MAX_MEMORY_MESSAGES * 2:]

        print(f"--- END OF STREAMING ENHANCED RETRIEVAL WITH CITATIONS FOR EXPLICIT ROLE: {explicit_role} ---\n")
        
        # Yield the citations and sources at the end
        # Note: This will be handled separately in the streaming endpoint

    except Exception as e:
        print(f"🔧 Error in streaming enhanced retrieval pipeline with citations: {e}")
        yield f"Unable to answer due to error: {e}"

def generate_dynamic_suggestions_with_role(query, context, answer, explicit_role, max_suggestions=2):
    """
    Generate short, actionable follow-up suggestions based on explicit role
    """
    try:
        # Use the regular LLM for suggestions (not code model)
        model = llm
        
        # Truncate context if too long
        truncated_context = context[:1500] if len(context) > 1500 else context
        
        # Role-specific suggestion guidance
        role_guidance = {
            "Admin": "administrative tasks, user management, security configurations, system maintenance, audit procedures",
            "Operator": "operational procedures, alarm management, daily monitoring tasks, emergency responses, status checking",
            "Commissioning Engineer": "technical setup, configuration parameters, testing procedures, troubleshooting methods, integration steps"
        }
        
        role_focus = role_guidance.get(explicit_role, "system usage and procedures")
        
        # Create prompt for generating role-specific suggestions
        suggestions_prompt = f"""Based on the user query, documentation context, and current answer, suggest {max_suggestions} short, actionable follow-up options for a {explicit_role}.

USER QUERY: {query}

DOCUMENTATION CONTEXT:
{truncated_context}

CURRENT ANSWER:
{answer}

USER ROLE: {explicit_role}
ROLE FOCUS: {role_focus}

REQUIREMENTS:
1. Generate EXACTLY {max_suggestions} suggestions
2. Each suggestion must be ≤ 7 words
3. Make them actionable and role-specific for {explicit_role}
4. Focus on: {role_focus}
5. Ensure suggestions are strictly related to the documentation context provided
6. Focus on logical next steps from a {explicit_role} perspective
7. Do NOT include emojis, special characters, or unicode symbols - plain text only
8. Output in JSON list format: ["suggestion 1", "suggestion 2"]

Examples for {explicit_role}:
- Admin: ["Configure user permissions", "Set up backup schedule"]
- Operator: ["Check alarm history", "Monitor system status"]  
- Commissioning Engineer: ["Test configuration settings", "Validate system integration"]

Generate role-specific suggestions now (plain text, no emojis):"""

        # Get response from model
        raw_output = model.invoke(suggestions_prompt)
        raw_text = str(raw_output).strip()
        
        # Try to parse as JSON first
        suggestions = []
        try:
            import json
            import re
            
            # Look for JSON array pattern
            json_match = re.search(r'\[.*?\]', raw_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                suggestions = json.loads(json_str)
            else:
                # Fallback: extract from raw lines
                lines = raw_text.split('\n')
                for line in lines:
                    line = line.strip()
                    if line and (line.startswith('"') or line.startswith('-') or line.startswith('•')):
                        # Clean up the line
                        clean_line = line.strip('"').strip('-').strip('•').strip()
                        if clean_line and len(clean_line.split()) <= 7:
                            suggestions.append(clean_line)
                            if len(suggestions) >= max_suggestions:
                                break
                                
        except (json.JSONDecodeError, Exception) as e:
            print(f"JSON parsing failed, using fallback: {e}")
            # Fallback: extract suggestions from raw text
            lines = raw_text.split('\n')
            for line in lines:
                line = line.strip()
                if line and not line.startswith(('USER', 'DOCUMENTATION', 'CURRENT', 'REQUIREMENTS')):
                    # Clean common prefixes and formatting
                    clean_line = re.sub(r'^[\d\.\-\•\*\[\]"]*\s*', '', line)
                    clean_line = clean_line.strip('"').strip(',').strip()
                    
                    if clean_line and len(clean_line.split()) <= 7 and len(clean_line) > 3:
                        suggestions.append(clean_line)
                        if len(suggestions) >= max_suggestions:
                            break
        
        # Ensure we have exactly max_suggestions items (pad with role-specific ones if needed)
        if len(suggestions) < max_suggestions:
            role_fallbacks = {
                "Admin": ["Configure user access", "Review system logs", "Check security settings", "Set backup procedures"],
                "Operator": ["Monitor system status", "Check active alarms", "Review daily reports", "Verify operations"],
                "Commissioning Engineer": ["Test system configuration", "Validate installation", "Check technical specs", "Run diagnostics"]
            }
            
            fallback_suggestions = role_fallbacks.get(explicit_role, ["View related documentation", "Check system configuration"])
            
            for generic in fallback_suggestions:
                if len(suggestions) < max_suggestions:
                    suggestions.append(generic)
                else:
                    break
        
        # Truncate to max_suggestions if we got too many
        suggestions = suggestions[:max_suggestions]
        
        # Remove any emojis or special unicode characters from suggestions
        import re
        cleaned_suggestions = []
        for suggestion in suggestions:
            if not suggestion:  # Skip empty suggestions
                continue
            # Remove emojis and other unicode symbols (keep only basic ASCII and common punctuation)
            cleaned = re.sub(r'[^\x00-\x7F]+', '', suggestion)  # Remove non-ASCII characters
            cleaned = re.sub(r'[\U00010000-\U0010ffff]', '', cleaned)  # Remove emoji range
            cleaned = cleaned.strip()
            if cleaned:  # Only add non-empty suggestions after cleaning
                cleaned_suggestions.append(cleaned)
        
        print(f"🔥 Generated {len(cleaned_suggestions)} role-specific suggestions for {explicit_role}: {cleaned_suggestions}")
        return cleaned_suggestions
        
    except Exception as e:
        print(f"Error generating dynamic suggestions for {explicit_role}: {e}")
        # Return role-specific fallback suggestions
        role_fallbacks = {
            "Admin": ["Configure user access", "Review system logs"],
            "Operator": ["Monitor system status", "Check active alarms"],
            "Commissioning Engineer": ["Test system configuration", "Validate installation"]
        }
        return role_fallbacks.get(explicit_role, ["View documentation", "Check configuration"])[:max_suggestions]

def execute_primary_pipeline(
    query: str,
    user_id: str,
    explicit_role: str,
    chat_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the end-to-end retrieval + generation pipeline and return structured payload."""

    session_id, conversation_history = ensure_session_context(user_id, chat_id)
    payload: Dict[str, Any] = {
        "response": "",
        "suggestions": [],
        "images": [],
        "user_role": explicit_role,
        "blocked_by_guardrails": False,
        "project_id": selected_project_id,
        "vector_db_path": vector_db_path,
        "documents_path": current_directory,
        "guardrails": guardrails_config,
        "session_id": session_id,
        "chat_id": chat_id,
        "image_id": None,
        "image_hash": None,
        "status": "ok",
        "error": None,
    }

    try:
        is_diagram_request, modified_query = process_diagram_request(query)
        if is_diagram_request:
            query = modified_query

        if is_test_case_generation_request(query):
            db_path = (
                user_file_contexts[user_id]["vector_db_path"]
                if user_id in user_file_contexts
                and user_file_contexts[user_id]["context_type"] == "file"
                else vector_db_path
            )

            result = generate_test_cases(query, db_path, user_id, session_id, chat_id)
            conversation_history.append(f"Q: {query}\nA: {result}")
            conversation_histories[user_id]["history"] = conversation_history[-10:]

            dbf.save_chat_to_db(
                user_id=user_id,
                user_prompt=query,
                response=result,
                conversation_histories=conversation_histories,
                user_file_contexts=user_file_contexts,
                test_output_dir=TEST_OUTPUT_DIR,
                api_base_url=API_BASE_URL,
                image_id=None,
                image_hash=None,
                chat_id=chat_id,
            )

            payload.update({"response": result, "status": "testcase"})
            return payload

        image_id = None
        image_hash = None

        if user_id in user_file_contexts:
            context_info = user_file_contexts[user_id]
            if context_info["context_type"] == "image":
                result = image_handling(context_info["file_path"], query)
                if "image_id" not in context_info or "image_hash" not in context_info:
                    image_id, image_hash = dbf.save_image_to_db(
                        context_info["file_path"], user_id, IMAGE_JSON, API_BASE_URL
                    )
                    if image_id and image_hash:
                        context_info["image_id"] = image_id
                        context_info["image_hash"] = image_hash
                        user_file_contexts[user_id] = context_info
            else:
                user_db = FAISS.load_local(
                    folder_path=context_info["vector_db_path"],
                    index_name=index_name,
                    embeddings=embed,
                    allow_dangerous_deserialization=True,
                )
                result = retrieve_and_answer_with_memory_citations_explicit_role(
                    user_db, query, user_id, explicit_role, session_id, chat_id
                )
        else:
            main_db = FAISS.load_local(
                folder_path=vector_db_path,
                index_name=index_name,
                embeddings=embed,
                allow_dangerous_deserialization=True,
            )
            result = retrieve_and_answer_with_memory_citations_explicit_role(
                main_db, query, user_id, explicit_role, session_id, chat_id
            )

        if is_guardrails_refusal_message(result):
            refusal_response = result.strip() or GUARDRAILS_REFUSAL
            conversation_history.append(f"Q: {query}\nA: {refusal_response}")
            conversation_histories[user_id]["history"] = conversation_history[-10:]

            dbf.save_chat_to_db(
                user_id=user_id,
                user_prompt=query,
                response=refusal_response,
                conversation_histories=conversation_histories,
                user_file_contexts=user_file_contexts,
                test_output_dir=TEST_OUTPUT_DIR,
                api_base_url=API_BASE_URL,
                image_id=image_id,
                image_hash=image_hash,
                chat_id=chat_id,
            )

            payload.update(
                {
                    "response": refusal_response,
                    "blocked_by_guardrails": True,
                    "status": "refused",
                    "image_id": image_id,
                    "image_hash": image_hash,
                }
            )
            return payload

        result = validate_and_improve_response(result, query)
        handle_code_block_extraction(query, result)

        if user_id in user_file_contexts:
            context_info = user_file_contexts[user_id]
            if context_info["context_type"] == "file":
                user_db = FAISS.load_local(
                    folder_path=context_info["vector_db_path"],
                    index_name=index_name,
                    embeddings=embed,
                    allow_dangerous_deserialization=True,
                )
                retriever = user_db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
                docs = retriever.invoke(query)
                context_text = "\n".join([doc.page_content[:500] for doc in docs])
            else:
                context_text = "Image or other context"
        else:
            main_db = FAISS.load_local(
                folder_path=vector_db_path,
                index_name=index_name,
                embeddings=embed,
                allow_dangerous_deserialization=True,
            )
            retriever = main_db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
            docs = retriever.invoke(query)
            context_text = "\n".join([doc.page_content[:500] for doc in docs])

        suggestions = generate_dynamic_suggestions_with_role(
            query, context_text, result, explicit_role, max_suggestions=2
        )

        retrieved_images = get_retrieved_images()
        clear_retrieved_images()

        if is_diagram_request:
            diagram_result = process_and_display_diagram(query, result)
            if isinstance(diagram_result, dict) and "image_data" in diagram_result:
                payload["image_data"] = diagram_result["image_data"]
                payload["image_format"] = diagram_result.get("image_format", "png")
                image_id = diagram_result.get("image_id")
                image_hash = diagram_result.get("image_hash")
                result += "\n\n[Diagram generated and displayed above]"

        conversation_history.append(f"Q: {query}\nA: {result}")
        conversation_histories[user_id]["history"] = conversation_history[-10:]

        dbf.save_chat_to_db(
            user_id=user_id,
            user_prompt=query,
            response=result,
            conversation_histories=conversation_histories,
            user_file_contexts=user_file_contexts,
            test_output_dir=TEST_OUTPUT_DIR,
            api_base_url=API_BASE_URL,
            image_id=image_id,
            image_hash=image_hash,
            chat_id=chat_id,
        )

        payload.update(
            {
                "response": result,
                "suggestions": suggestions,
                "images": retrieved_images,
                "image_id": image_id,
                "image_hash": image_hash,
            }
        )
        return payload

    except Exception as exc:
        error_msg = f"Error processing query: {exc}"
        print(error_msg)
        payload.update(
            {
                "response": error_msg,
                "blocked_by_guardrails": True,
                "status": "error",
                "error": str(exc),
            }
        )
        return payload

# ---------------------------------------------------------------------------
# Guardrails bridging helpers (NeMo ↔ FastAPI backend)
# ---------------------------------------------------------------------------

def build_guardrails_context(
    user_id: str,
    explicit_role: str,
    chat_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the metadata NeMo Guardrails expects for flows/actions."""

    session_id, _ = ensure_session_context(user_id, chat_id)

    return {
        "user_id": user_id,
        "role": explicit_role,
        "project_id": selected_project_id,
        "project_name": active_project.display_name,
        "documents_path": current_directory,
        "vector_db_path": vector_db_path,
        "guardrails_config": guardrails_config,
        "company_policy": get_company_policy_text(),
        "chat_id": chat_id,
        "session_id": session_id,
    }


def _summarize_documents(documents_path: str, limit: int = 6) -> str:
    """Return a short, user-friendly summary of available documents."""

    if not documents_path or not os.path.exists(documents_path):
        return "Document library is currently unavailable."

    folder = Path(documents_path)
    candidates: List[Path] = []

    for suffix in (".pdf", ".docx", ".doc", ".txt"):
        candidates.extend(folder.rglob(f"*{suffix}"))

    if not candidates:
        return "No indexed documents are available for this project yet."

    candidates = sorted(candidates, key=lambda path: path.name.lower())[:limit]
    lines = ["Here are some available documents:"]
    for path in candidates:
        relative = path.relative_to(folder)
        lines.append(f"- {relative.as_posix()}")

    if len(candidates) == limit:
        lines.append("- …and more in the library. Use precise queries to search them.")

    return "\n".join(lines)


def _guardrails_rag_handler(query: str, context: Optional[Dict[str, Any]] = None) -> str:
    """Bridge NeMo actions to the primary retrieval pipeline."""

    ctx = context or {}
    user_id = ctx.get("user_id", "nemo_user")
    explicit_role = ctx.get("role", ctx.get("explicit_role", "Operator"))
    chat_id = ctx.get("chat_id")
    session_id = ctx.get("session_id")

    try:
        payload = execute_primary_pipeline(query, user_id, explicit_role, chat_id, session_id)
    except Exception as exc:
        logger.exception("Guardrails RAG handler failed: %s", exc)
        payload = {
            "response": GUARDRAILS_REFUSAL,
            "blocked_by_guardrails": True,
            "status": "error",
            "error": str(exc),
        }

    store_action_payload(payload)
    return payload.get("response", GUARDRAILS_REFUSAL)


def _guardrails_list_documents_handler(context: Optional[Dict[str, Any]] = None) -> str:
    ctx = context or {}
    documents_path = ctx.get("documents_path") or current_directory
    summary = _summarize_documents(documents_path)
    store_action_payload({"response": summary, "status": "list_documents"})
    return summary


def _extract_guardrails_text(result: Any) -> str:
    """Normalize NeMo responses (dict/list/str) into plain text."""

    if isinstance(result, list) and result:
        last = result[-1]
        if isinstance(last, dict):
            return str(last.get("content", "")).strip()
        return str(last).strip()

    if isinstance(result, dict):
        return str(result.get("content", "")).strip()

    return str(result or "").strip()


async def run_guardrails_dialog(query: str, context: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Execute the NeMo rails flows and return (assistant_text, payload)."""

    if nemo_rails is None:
        return None, None

    try:
        messages = [{"role": "user", "content": query}]
        options = {"context": context}
        result = await nemo_rails.generate_async(messages=messages, options=options)
        payload = consume_action_payload()
        assistant_text = _extract_guardrails_text(result)
        return assistant_text, payload
    except Exception as exc:
        logger.error("NeMo guardrails dialog failed: %s", exc)
        return None, consume_action_payload()


try:
    register_rag_handler(_guardrails_rag_handler)
    register_list_documents_handler(_guardrails_list_documents_handler)
    logger.info("✅ Guardrails backend handlers registered")
except Exception as handler_exc:
    logger.error("❌ Failed to register guardrails handlers: %s", handler_exc)

# ---------- END: Refactored retrieval + structured-answer pipeline ----------

def handle_query_with_appropriate_model(query, vector_db, conversation_history, user_id=None, session_id=None, chat_id=None):
    """Use memory-based retrieval if user_id is provided, otherwise fall back to conversation history"""
    if user_id:
        return retrieve_and_answer_with_memory(vector_db, query, user_id, session_id, chat_id)
    return retrieve_and_answer_with_best_retriever(vector_db, query, conversation_history)

def retrieve_and_answer_with_best_retriever(vector_db, query, conversation_history):
    """Use advanced retrieval techniques to get the best response with model selection"""
    model = llm
    print(f"\n--- USING MODEL: {llm_model} FOR BEST RETRIEVER ---")
    
    # Query expansion for better retrieval
    expanded_query = query
    if conversation_history and len(conversation_history) > 0:
        # Get last exchange to provide context
        last_exchange = conversation_history[-1]
        # Simple context augmentation
        if "Q:" in last_exchange and len(query.split()) < 15:
            expanded_query = f"{query} (Follow-up to: {last_exchange.split('Q:')[1].split('A:')[0].strip()})"
    
    # Setup retrievers
    retrievers = setup_retrievers(vector_db, model)
    
    # Try with different retrievers
    docs = []
    for retriever_name in ["Similarity", "Base", "MMR"]:  # Try similarity first as it's most reliable
        if retriever_name in retrievers:
            try:
                retriever = retrievers[retriever_name]
                docs = retriever.invoke(expanded_query)
                if docs:
                    break
            except Exception as e:
                print(f"Error with {retriever_name} retriever: {e}")
                continue
    
    try:
        # Check if we have sufficient documents
        if len(docs) == 0:
            # Fallback: retry with simpler query if we got no results
            simple_query = " ".join(query.split()[:6]) if len(query.split()) > 6 else query
            try:
                retriever = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": 6})
                docs = retriever.invoke(simple_query)
            except:
                pass
            
            if len(docs) == 0:
                return "I couldn't find any relevant information in the documents to answer your question. Could you rephrase your query or ask about a different topic covered in the documentation?"
        
        # Extract context and sources with better formatting
        context_parts = []
        sources = set()
        
        for doc in docs:
            # Add document content with metadata
            doc_part = doc.page_content
            
            # Add page number reference if available
            if 'page' in doc.metadata:
                doc_part += f" [Page {doc.metadata['page']}]"
            
            context_parts.append(doc_part)
            
            # Add source information
            if "source" in doc.metadata:
                sources.add(doc.metadata["source"])
            elif "filename" in doc.metadata:
                sources.add(doc.metadata["filename"])
        
        # Join context with clear document separators
        context = "\n\n---\n\n".join(context_parts)
        
        formatted_prompt = system_prompt_template.format(
            query=query,
            context=context
        )

        # Get response from SELECTED MODEL
        response = str(model.invoke(formatted_prompt))
        
        # Post-process response to ensure it's well-formatted
        if not response.strip():
            response = "I couldn't generate a meaningful response from the available information."
        
        # Make sure sources are included with download links
        if sources and "Sources:" not in response:
            # Get server IP for download links
            server_ip = "localhost"
            result = response + format_sources_with_download_links(sources, server_ip, "5001")
        else:
            result = response

        print(f"--- END OF {llm_model} RESPONSE ---\n")
        return result
    except Exception as e:
        print(f"Error with enhanced retrieval: {e}")
        return f"Unable to answer the query due to an error: {str(e)}"

def extract_code_block(bot_message):
    """
    Extracts the first code block from a bot message.
    Code blocks are identified by triple backticks (```).
    
    Args:
        bot_message (str): The message from the bot containing code blocks
        
    Returns:
        str or None: The extracted code block without language identifier,
                     or None if no code block is found
    """
    # Check if message contains code blocks
    if "```" not in bot_message:
        return None
    
    # Split the message by code block markers
    parts = bot_message.split("```")
    
    # We need at least 3 parts for a complete code block (text before, code, text after)
    if len(parts) < 3:
        return None
    
    # Extract the content of the first code block
    code_block = parts[1].strip()
    
    # Remove language identifier if present (like "python", "javascript", etc.)
    if '\n' in code_block:
        first_line = code_block.split('\n', 1)[0].strip()
        # Check if the first line is a language identifier (no code symbols)
        if first_line and not any(symbol in first_line for symbol in ['#', '//', '/*', '*', '<', '=']):
            if len(code_block.split('\n', 1)) > 1:
                code_block = code_block.split('\n', 1)[1]
    
    return code_block

def handle_code_block_extraction(query, result):
    """Extract and log the first code block found in the response, if any."""
    if "```" not in result:
        return

    code_block = extract_code_block(result)
    if code_block:
        print("\n--- EXTRACTED CODE BLOCK ---")
        print(code_block)
        print("--- END OF CODE BLOCK ---\n")

def validate_and_improve_response(response, query):
    """Check response quality and improve if needed, including formatting"""
    if is_guardrails_refusal_message(response):
        return response
    
    # Check if response seems empty or generic
    if len(response.strip()) < 50 or "I don't have enough information" in response:
        return response + "\n\nNote: The information available in the documents may be limited for this specific query."
    
    # Check if response contains source citations
    if "Sources:" not in response and "sources:" not in response:
        return response + "\n\nNote: Please refer to the original documents for verification."
    
    # Check if query asked for specific numeric values and response contains numbers
    if any(term in query.lower() for term in ['how many', 'how much', 'what percentage', 'what value']):
        if not any(char.isdigit() for char in response):
            return response + "\n\nNote: The specific numeric values you requested may not be explicitly stated in the documents."
    
    # Apply formatting improvements
    response = improve_response_formatting(response)
    
    return response

def improve_response_formatting(response: str) -> str:
    """
    Enhanced response formatting for better readability in markdown.
    Implements improved spacing, headings, lists, and visual hierarchy.
    
    Key improvements:
    - Clear heading hierarchy (# for main, ## for sections, ### for subsections)
    - Proper spacing between sections (blank lines before/after headings and lists)
    - Bold key terms for quick scanning
    - Consistent bullet/numbered list formatting with proper indentation
    - Code/URL formatting with backticks
    - Horizontal rules to separate major sections
    """
    lines = response.split('\n')
    improved_lines = []
    previous_was_heading = False
    previous_was_list = False
    previous_was_blank = False
    in_code_block = False
    list_depth = 0
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        
        # Handle code blocks - preserve them as-is
        if stripped.startswith('```'):
            in_code_block = not in_code_block
            if improved_lines and improved_lines[-1].strip() and not previous_was_blank:
                improved_lines.append('')
            improved_lines.append(line)
            previous_was_blank = False
            continue
        
        if in_code_block:
            improved_lines.append(line)
            continue
        
        # Skip empty lines temporarily - we'll add them strategically
        if not stripped:
            if not previous_was_blank and improved_lines and improved_lines[-1].strip():
                improved_lines.append('')
                previous_was_blank = True
            continue
        
        previous_was_blank = False
        
        # Detect if line is a heading
        is_heading = False
        heading_level = 0
        
        # Check if already has markdown heading
        if stripped.startswith('#'):
            is_heading = True
            heading_level = len(stripped) - len(stripped.lstrip('#'))
        # Detect lines that look like headings (end with colon, title case, short)
        elif stripped.endswith(':') and len(stripped.split()) <= 8:
            is_heading = True
            # Determine heading level based on context
            if i == 0 or any(word.lower() in ['purpose', 'overview', 'introduction'] for word in stripped.lower().split()):
                heading_level = 2
                stripped = f"## {stripped}"
            elif any(word.lower() in ['steps', 'procedure', 'verification', 'notes', 'requirements'] for word in stripped.lower().split()):
                heading_level = 2
                stripped = f"## {stripped}"
            else:
                heading_level = 3
                stripped = f"### {stripped}"
        
        # Add spacing around headings for breathing room
        if is_heading:
            # Add blank line before heading (except first line or after another heading)
            if improved_lines and not previous_was_heading:
                if improved_lines[-1].strip() and improved_lines[-1].strip() != '---':
                    improved_lines.append('')
            
            # Add horizontal rule before major sections (## level)
            if heading_level == 2 and i > 0 and improved_lines:
                # Check if we haven't just added one
                if improved_lines[-1] != '---' and (not improved_lines or improved_lines[-1].strip()):
                    improved_lines.append('')
                    improved_lines.append('---')
                    improved_lines.append('')
        
        # Detect and format list items
        is_list = False
        current_depth = 0
        
        # Calculate indentation depth (spaces/tabs before list marker)
        indent_match = line[:len(line) - len(line.lstrip())]
        indent_spaces = indent_match.count(' ') + (indent_match.count('\t') * 4)
        
        # Check for various list formats
        if stripped.startswith(('- ', '* ', '• ')):
            is_list = True
            # Use 3 spaces per indentation level for better readability
            # 0 spaces = main bullet, 3 spaces = sub-bullet, 6 spaces = nested sub-bullet
            if indent_spaces >= 6:
                current_depth = 2
                indent_prefix = '      '  # 6 spaces for deeply nested items
            elif indent_spaces >= 3:
                current_depth = 1
                indent_prefix = '   '  # 3 spaces for sub-items
            else:
                current_depth = 0
                indent_prefix = ''  # No indent for main items
            
            content = stripped[2:].strip()
            stripped = f"{indent_prefix}- {content}"
            
        elif any(stripped.startswith(f"{n}. ") for n in range(1, 100)):
            is_list = True
            # Numbered lists should not be indented, only their sub-bullets
            # Keep numbered format but ensure proper spacing
            match = None
            for n in range(1, 100):
                if stripped.startswith(f"{n}. "):
                    match = (n, stripped[len(f"{n}. "):])
                    break
            if match:
                num, content = match
                # Numbered items themselves don't get indented
                indent_prefix = ''
                current_depth = 0
                
                # Bold the first action word if it looks like a step name
                content_stripped = content.strip()
                if ':' in content_stripped:
                    # Format: "1. **Step Name:** Description"
                    name_part, desc_part = content_stripped.split(':', 1)
                    if len(name_part.split()) <= 5:
                        stripped = f"{num}. **{name_part.strip()}:** {desc_part.strip()}"
                    else:
                        stripped = f"{num}. {content_stripped}"
                elif content_stripped[0].isupper() and len(content_stripped.split()) >= 3:
                    # Check if first 2-3 words could be a bold step name
                    words = content_stripped.split()
                    if len(words[0]) + len(words[1] if len(words) > 1 else '') <= 25:
                        # Just keep it as is - let the LLM decide what to bold
                        stripped = f"{num}. {content_stripped}"
                    else:
                        stripped = f"{num}. {content_stripped}"
                else:
                    stripped = f"{num}. {content_stripped}"
        
        # Add blank line before list if transitioning from non-list
        if is_list and not previous_was_list and improved_lines:
            if improved_lines[-1].strip() and not previous_was_heading:
                improved_lines.append('')
        
        # Add blank line after list if transitioning to non-list
        if not is_list and previous_was_list and improved_lines:
            if improved_lines[-1].strip():
                improved_lines.append('')
        
        # Format inline code and URLs
        if '`' not in stripped:
            # Auto-format URLs
            if 'http://' in stripped or 'https://' in stripped:
                import re
                stripped = re.sub(r'(https?://[^\s\)]+)', r'`\1`', stripped)
        
        improved_lines.append(stripped)
        previous_was_heading = is_heading
        previous_was_list = is_list
        list_depth = current_depth if is_list else 0
    
    # Join lines and ensure proper spacing
    result = '\n'.join(improved_lines)
    
    # Clean up multiple consecutive blank lines (max 2)
    while '\n\n\n\n' in result:
        result = result.replace('\n\n\n\n', '\n\n\n')
    
    # Ensure sections are well separated
    result = result.replace('\n## ', '\n\n## ')
    result = result.replace('\n### ', '\n\n### ')
    
    # Clean up extra spacing around horizontal rules
    result = result.replace('\n\n---\n\n\n', '\n\n---\n\n')
    result = result.replace('---\n\n\n', '---\n\n')
    
    return result.strip()

def process_diagram_request(query):
    """
    Check if the query is requesting a diagram and determine if a specific format is requested.
    If no format is specified, default to Graphviz DOT syntax.
    
    Args:
        query (str): The user query
        
    Returns:
        tuple: (is_diagram_request, modified_query)
            - is_diagram_request (bool): True if the query is asking for a diagram
            - modified_query (str): Original query or modified to specify Graphviz
    """
    # Check if query is asking for a diagram
    diagram_keywords = DIAGRAM_KEYWORDS
    is_diagram_request = any(keyword in query.lower() for keyword in diagram_keywords)
    
    if not is_diagram_request:
        return False, query
        
    # Check if a specific format is already mentioned
    format_keywords = FORMAT_KEYWORDS
    has_format_specified = any(keyword in query.lower() for keyword in format_keywords)
    
    # If no format is specified, add Graphviz to the query with DOT syntax instruction
    if not has_format_specified:
        modified_query = query + " using Graphviz DOT syntax (not Python code)"
        return True, modified_query
    elif "graphviz" in query.lower() and "dot syntax" not in query.lower():
        # Ensure DOT syntax is specified for Graphviz
        modified_query = query + " (use direct DOT syntax, not Python code)"
        return True, modified_query
    
    return True, query

def fix_diagram_syntax_with_llm(original_code, error_message, original_query):
    """
    Ask the LLM to fix syntax errors in diagram code
    
    Args:
        original_code (str): The original code with syntax errors
        error_message (str): The error message from the diagram tool
        original_query (str): The original user query for context
        
    Returns:
        str: Fixed code or None if couldn't fix
    """
    try:
        # Create a prompt for fixing the syntax error
        fix_prompt = config.get("fix_prompt_template", """
You are a diagram code expert. The following diagram code has syntax errors. Please fix the code.

Original query: {original_query}

Original code:
{original_code}

Error message:
{error_message}

Please provide ONLY the fixed code, with no explanations or markdown formatting.
        """).format(
            original_code=original_code,
            error_message=error_message,
            original_query=original_query
        )

        print("💻 Sending fix request to LLM...")
        response = llm.invoke(fix_prompt)
        fixed_code = str(response).strip()
        
        # Remove think blocks if present
        fixed_code = remove_think_blocks(fixed_code)
        
        # Clean up the response (remove any markdown formatting if present)
        if "```" in fixed_code:
            # Extract code from markdown if present
            parts = fixed_code.split("```")
            if len(parts) >= 3:
                fixed_code = parts[1].strip()
                # Remove language identifier if present
                if '\n' in fixed_code:
                    lines = fixed_code.split('\n')
                    if lines[0].strip() in ['dot', 'graphviz', 'digraph']:
                        fixed_code = '\n'.join(lines[1:])
        
        # Basic validation - check if it looks like valid DOT syntax
        if "digraph" in fixed_code and "{" in fixed_code and "}" in fixed_code:
            print("🔧 LLM provided what appears to be valid DOT syntax")
            return fixed_code
        else:
            print("🔧 LLM response doesn't look like valid DOT syntax")
            return None
            
    except Exception as e:
        print(f"🔧 Error asking LLM to fix syntax: {e}")
        return None

def process_and_display_diagram_with_retry(query, result, max_attempts=3):
    """
    Enhanced diagram processing with automatic error correction and retry mechanism
    
    Args:
        query (str): The user query
        result (str): The response containing the code block
        max_attempts (int): Maximum number of retry attempts
    
    Returns:
        dict or str: Dictionary containing success message and image data, or error message string
    """
    
    # Extract the initial code block
    code_block = extract_code_block(result)
    if not code_block:
        return "No code block found in the response."

    # Determine the type of diagram based on the query
    output_path = os.path.join(TEST_OUTPUT_DIR, f"diagram_{int(time.time())}")
    
    # Determine diagram type
    if "graphviz" in query.lower():
        diagram_type = "graphviz"
    elif "mermaid" in query.lower():
        diagram_type = "mermaid"
    else:
        diagram_type = "graphviz"  # Default to graphviz
    
    current_code = code_block
    retry_count = 0
    
    while (retry_count < max_attempts):
        try:
            print(f"Attempting diagram generation (attempt {retry_count + 1}/{max_attempts})...")
            
            # Try to generate the diagram
            if (diagram_type == "graphviz"):
                graphviz_tool = GraphvizTool()
                response = graphviz_tool.run(current_code, f"{output_path}_attempt_{retry_count}")
            elif (diagram_type == "mermaid"):
                mermaid_tool = MermaidTool()
                response = mermaid_tool.run(current_code, f"{output_path}_attempt_{retry_count}")
            
            # Check if the response is successful
            if isinstance(response, dict) and "image_data" in response:
                # Success! Save image metadata and return
                image_id, image_hash = dbf.save_image_to_db(response["image_path"], "system", IMAGE_JSON, API_BASE_URL)
                
                print(f"🔧 Diagram generated successfully on attempt {retry_count + 1}")
                return {
                    "message": f"{response['message']} (Generated after {retry_count + 1} attempt{'s' if retry_count > 0 else ''})",
                    "image_data": response["image_data"],
                    "image_format": response["format"],
                    "image_id": image_id,
                    "image_hash": image_hash
                }
            elif isinstance(response, str) and "Error:" in response:
                # Error occurred, try to fix it
                print(f"🔧 Diagram generation failed on attempt {retry_count + 1}: {response}")
                
                if retry_count < max_attempts - 1:  # Don't retry on last attempt
                    print("🔧 Attempting to fix the code...")
                    current_code = fix_diagram_syntax_with_llm(current_code, response, query)
                    if current_code:
                        print("🔧 Code correction received, retrying...")
                        retry_count += 1
                        continue
                    else:
                        print("🔧 Failed to get code correction")
                        break
                else:
                    print("🔧 Max retries reached")
                    break
            else:
                # Unexpected response format
                print(f"🔧 Unexpected response format: {response}")
                break
                
        except Exception as e:
            print(f"🔧 Exception during diagram generation: {e}")
            if retry_count < max_attempts - 1:
                print("🔧 Attempting to fix the code due to exception...")
                current_code = fix_diagram_syntax_with_llm(current_code, str(e), query)
                if current_code:
                    retry_count += 1
                    continue
                else:
                    break
            else:
                break
    
    # If we get here, all retries failed
    return f"Failed to generate diagram after {max_attempts} attempts. Last error: {response if 'response' in locals() else 'Unknown error'}"

def process_and_display_diagram(query, result):
    """Process and display diagram - now calls the enhanced version with retry"""
    return process_and_display_diagram_with_retry(query, result, max_attempts=3)

# --- Test Case Generation Functions ---
def is_test_case_generation_request(query):
    """
    Detect if the query is asking for manual test case generation.
    
    Args:
        query (str): The user query
        
    Returns:
        bool: True if query is about manual test case generation
    """
    test_case_keywords = [
        "generate test case", "create test case", "test case generation",
        "manual test case", "create manual test", "generate manual test",
        "testing scenario", "test scenario", "qa test case", "quality assurance test"
    ]
    
    # Check if query contains test case related keywords
    return any(keyword.lower() in query.lower() for keyword in test_case_keywords)

def generate_test_cases(query, vector_db_path, user_id, session_id=None, chat_id=None):
    """
    Generate manual test cases using both ContextTool and ManualTestCaseTool.
    
    Args:
        query (str): The user query
        vector_db_path (str): Path to the vector database
        user_id (str): User identifier
        session_id (str, optional): Session identifier for message history
        chat_id (str, optional): Chat identifier for existing conversations
        
    Returns:
        str: Generated test cases or error message
    """
    try:
        print("\n=== BACKEND: GENERATING MANUAL TEST CASES ===")
        print(f"User ID: {user_id}")
        print(f"Session ID: {session_id}")
        print(f"Chat ID: {chat_id}")
        print(f"Vector DB path: {vector_db_path}")
        
        # Get or create message history for this user/session
        if chat_id and session_id:
            # If loading existing chat, load its history
            message_history = load_existing_chat_into_history(user_id, chat_id, session_id)
            print(f"Loaded existing chat history for chat_id: {chat_id}")
        else:
            # Use or create history for current session
            message_history = get_or_create_message_history(user_id, session_id)
            print(f"Using session history for session_id: {session_id}")
        
        print("Generating context using contextTool...")
        context = contextTool.generate_context(query, base_url.split("//")[1].split(":")[0])  # Extract IP from base_url
        
        if context and not context.startswith("Error:"):
            print(f"Context generated successfully ({len(context)} characters)")
        else:
            print("Failed to generate context, proceeding with only vector DB")
            context = None
        
        print("Generating test cases with context and vector DB...")
        result = manualTestCase.generate_manual_test_cases(query, vector_db_path, base_url.split("//")[1].split(":")[0], context)
        print("Test cases generated successfully")
        
        # Update message history with new exchange
        message_history.add_user_message(query)
        message_history.add_ai_message(result)
        print("Updated message history with test case query and result")
        
        # Limit history size
        if len(message_history.messages) > MAX_MEMORY_MESSAGES * 2:  # *2 because we have pairs
            # Keep only the most recent messages
            message_history.messages = message_history.messages[-MAX_MEMORY_MESSAGES * 2:]
            print(f"Trimmed message history to {MAX_MEMORY_MESSAGES} exchanges")
        
        print("=== BACKEND: MANUAL TEST CASE GENERATION COMPLETED ===\n")
        return result
    except Exception as e:
        error_msg = f"Error generating test cases: {e}"
        print(f"🔧 {error_msg}")
        print("=== BACKEND: MANUAL TEST CASE GENERATION FAILED ===\n")
        return error_msg

# --- File Processing Functions ---
def clean_user_files(user_id):
    try:
        user_dir = os.path.join(temporary_Vector_db_path, user_id)
        if os.path.exists(user_dir):
            shutil.rmtree(user_dir)
        if user_id in user_file_contexts:
            del user_file_contexts[user_id]
    except Exception as e:
        print(f"Error cleaning user files: {e}")

def image_handling(image_path, prompt=None):
    message = (
        "Image analysis is currently disabled in this deployment. "
        "Stored images can still be uploaded and referenced, but no automated "
        "description will be generated."
    )
    print(message)
    return message

def get_user_file_directory(user_id):
    user_dir = os.path.join(temporary_Vector_db_path, user_id)
    os.makedirs(user_dir, exist_ok=True)
    return user_dir

def extract_text_from_doc(file_path):
    try:
        # Try a simple binary read approach - this won't produce clean text
        # but can extract some content without dependencies
        with open(file_path, 'rb') as file:
            content = file.read()
            
        # Extract text from binary content (very basic approach)
        text = ""
        in_text = False
        for i in range(len(content)-1):
            if content[i] == 0 and content[i+1] == 0:
                in_text = False
            elif 32 <= content[i] <= 126 and in_text:  # ASCII printable characters
                text += chr(content[i])
            elif not in_text and 32 <= content[i] <= 126:
                possible_text = ""
                j = i
                while j < len(content) and 32 <= content[j] <= 126:
                    possible_text += chr(content[j])
                    j += 1
                    
                if len(possible_text) > 20:  # Only consider chunks of reasonable length
                    text += possible_text + "\n"
                    in_text = True
        
        # Clean up extracted text
        text = ' '.join(text.split())  # Remove extra whitespace
        
        # Create document with extracted text
        from langchain.schema.document import Document
        return [Document(page_content=text, metadata={"source": file_path})]
    except Exception as e:
        print(f"Error extracting text from .doc file: {e}")
        from langchain.schema.document import Document
        return [Document(page_content="Error extracting text from document.", metadata={"source": file_path})]

def get_loader(file_path, doc):
    file_extension = os.path.splitext(doc.lower())[1]
    
    loaders = {
        '.pdf': PyPDFLoader(file_path, extract_images=False),
        '.docx': Docx2txtLoader(file_path),  # Doesn't require LibreOffice
        '.txt': TextLoader(file_path, encoding='utf-8'),
        '.csv': CSVLoader(file_path)
    }
    
    # Get the specific loader or return None if not found
    return loaders.get(file_extension)

def load_excel_or_csv(file_path, doc):
    try:
        if doc.lower().endswith('.csv'):
            df = pd.read_csv(file_path, on_bad_lines='skip', low_memory=False)
        else:
            # Read all sheets from Excel file
            excel_file = pd.ExcelFile(file_path)
            sheets = excel_file.sheet_names
            dataframes = []
            
            for sheet in sheets:
                try:
                    sheet_df = pd.read_excel(file_path, sheet_name=sheet)
                    # Add sheet information to dataframe
                    sheet_df['_sheet_name'] = sheet
                    dataframes.append(sheet_df)
                except Exception as e:
                    print(f"Error reading sheet {sheet}: {e}")
                    continue
            
            # Combine all sheets
            if dataframes:
                df = pd.concat(dataframes, ignore_index=True)
            else:
                from langchain.schema.document import Document
                return [Document(page_content=f"Failed to extract data from Excel file {file_path}", 
                                metadata={"source": file_path})]
        
        # Handle non-string data more robustly
        for col in df.columns:
            df[col] = df[col].astype(str).replace('nan', '').replace('None', '')
        
        # More structured text representation of dataframe with headers
        records_as_text = []
        
        # Add column headers for context
        headers = "| " + " | ".join(col for col in df.columns if col != '_sheet_name') + " |"
        header_sep = "| " + " | ".join("-" * len(col) for col in df.columns if col != '_sheet_name') + " |"
        
        for i in range(df.shape[0]):
            row = df.iloc[i]
            if '_sheet_name' in row:
                sheet_name = row['_sheet_name']
                row_text = f"Sheet: {sheet_name}\n"
            else:
                row_text = ""
            
            # Add row data in table format
            row_text += "| "
            for col in df.columns:
                if col != '_sheet_name':
                    cell_value = str(row[col]).strip()
                    row_text += f"{cell_value} | "
            
            if i % 50 == 0:
                # Add headers periodically to maintain context
                row_text = f"{headers}\n{header_sep}\n{row_text}"
            
            records_as_text.append(row_text)
        
        # Advanced text splitting for better context preservation
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200, 
            separators=["\n\n", "\n", " ", ",", "", "\n- "]
        )
        from langchain.schema.document import Document
        documents = text_splitter.create_documents(records_as_text)
        
        # Add enhanced metadata to documents
        for i, doc_chunk in enumerate(documents):
            doc_chunk.metadata = {
                "source": file_path,
                "filename": os.path.basename(file_path),
                "file_type": "excel" if doc.lower().endswith(('.xls', '.xlsx')) else "csv",
                "chunk_id": i,
                "total_chunks": len(documents)
            }
            
        return documents
    except Exception as e:
        print(f"Error processing Excel/CSV file {file_path}: {e}")
        # Fallback to CSV loader if custom processing fails
        if doc.lower().endswith('.csv'):
            try:
                loader = CSVLoader(file_path)
                return loader.load()
            except:
                pass
        # Ultimate fallback - return error document
        from langchain.schema.document import Document
        return [Document(page_content=f"Error processing file: {str(e)}", 
                        metadata={"source": file_path, "error": str(e)})]

def split_document(documents, chunk_size=1000, chunk_overlap=300):
    # Determine document type to use specialized splitting
    doc_types = set()
    for doc in documents:
        if hasattr(doc, 'metadata') and "file_type" in doc.metadata:
            doc_types.add(doc.metadata["file_type"])
    
    # Adjust chunk size based on document type
    if "pdf" in doc_types:
        chunk_size = 1200  # Larger chunks for PDFs
        chunk_overlap = 400
    elif "excel" in doc_types or "csv" in doc_types:
        chunk_size = 800   # Smaller chunks for structured data
        chunk_overlap = 250
    
    # Use character splitter for reliability with improved separators
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", ":", ";", ",", " ", ""]
    )
    
    try:
        # Split documents and preserve all metadata
        docs = char_splitter.split_documents(documents)
        
        # Add chunk position metadata
        for i, doc in enumerate(docs):
            if hasattr(doc, 'metadata'):
                doc.metadata["chunk_position"] = i
                doc.metadata["total_chunks"] = len(docs)
        
        print(f"Split documents into {len(docs)} chunks.")
        return docs
    except Exception as e:
        print(f"Error splitting documents: {e}")
        return documents  # Return original if splitting fails

def handle_document_upload(file, user_id):
    # Create user-specific directory
    user_dir = get_user_file_directory(user_id)
    
    # Save file to user's directory
    file_path = os.path.join(user_dir, file.filename)
    with open(file_path, "wb") as f:
        f.write(file.file.read() if hasattr(file, "file") else file.read())
    
    # Process document based on extension
    file_extension = os.path.splitext(file.filename.lower())[1]
    
    if file_extension == '.doc':
        # Handle .doc files with our custom extraction function
        documents = extract_text_from_doc(file_path)
    else:
        # Handle other document types
        loader = get_loader(file_path, file.filename)
        if loader:
            documents = loader.load()
        else:
            # Fallback for unsupported file types
            from langchain.schema.document import Document
            documents = [Document(page_content=f"Unsupported file type: {file_extension}", metadata={"source": file_path})]
    
    # Add detailed metadata to each document
    for i, doc in enumerate(documents):
        if not hasattr(doc, 'metadata'):
            doc.metadata = {}
        doc.metadata.update({
            "source": file_path,
            "filename": file.filename,
            "page_number": i if 'page' not in doc.metadata else doc.metadata['page'],
            "file_type": file_extension
        })
    
    # Use more optimal chunking for better context preservation
    chunked_docs = split_document(documents, chunk_size=1000, chunk_overlap=400)
    
    # Create vector database in user's directory
    user_db_path = os.path.join(user_dir, "vector_db")
    os.makedirs(user_db_path, exist_ok=True)
    user_db = FAISS.from_documents(chunked_docs, embed)
    user_db.save_local(user_db_path, index_name=index_name)
    
    # Set up user's context
    user_file_contexts[user_id] = {
        "context_type": "file",
        "file_path": file_path,
        "file_name": file.filename,
        "vector_db_path": user_db_path,
        "total_chunks": len(chunked_docs)
    }
    
    print(f"File '{file.filename}' uploaded and processed into {len(chunked_docs)} chunks")
    return user_db

def handle_excel_upload(file, user_id):
    # Create user-specific directory
    user_dir = get_user_file_directory(user_id)
    
    # Save file to user's directory
    excel_path = os.path.join(user_dir, file.filename)
    with open(excel_path, "wb") as f:
        f.write(file.file.read() if hasattr(file, "file") else file.read())
    
    try:
        documents = load_excel_or_csv(excel_path, file.filename)
    except Exception as e:
        print(f"Error loading documents from {file.filename}: {e}")
        return None, f"Error loading documents from {file.filename}: {e}"
   
    # Use more optimal chunking
    chunked_docs = split_document(documents, chunk_size=800, chunk_overlap=300)
    
    # Create vector database in user's directory
    user_db_path = os.path.join(user_dir, "vector_db")
    os.makedirs(user_db_path, exist_ok=True)
    user_db = FAISS.from_documents(chunked_docs, embed)
    user_db.save_local(user_db_path, index_name=index_name)
    
    # Set up user's context
    user_file_contexts[user_id] = {
        "context_type": "file",
        "file_path": excel_path,
        "file_name": file.filename,
        "vector_db_path": user_db_path,
        "total_chunks": len(chunked_docs)
    }
    
    print(f"Excel file '{file.filename}' uploaded and processed into {len(chunked_docs)} chunks")
    return user_db, None

def handle_text_upload(file, user_id):
    # Create user-specific directory
    user_dir = get_user_file_directory(user_id)
    
    # Save file to user's directory
    text_path = os.path.join(user_dir, file.filename)
    with open(text_path, "wb") as f:
        f.write(file.file.read() if hasattr(file, "file") else file.read())
    
    # Use TextLoader for better encoding handling
    loader = TextLoader(text_path, encoding='utf-8')
    documents = loader.load()
    
    # Add metadata to text content
    for i, doc in enumerate(documents):
        if not hasattr(doc, 'metadata'):
            doc.metadata = {}
        doc.metadata.update({
            "source": text_path,
            "filename": file.filename,
            "chunk_id": i,
            "file_type": "text"
        })
    
    # Use more optimal chunking for text files
    chunked_docs = split_document(documents, chunk_size=1200, chunk_overlap=400)
    
    # Create vector database in user's directory
    user_db_path = os.path.join(user_dir, "vector_db")
    os.makedirs(user_db_path, exist_ok=True)
    user_db = FAISS.from_documents(chunked_docs, embed)
    user_db.save_local(user_db_path, index_name=index_name)
    
    # Set up user's context
    user_file_contexts[user_id] = {
        "context_type": "file",
        "file_path": text_path,
        "file_name": file.filename,
        "vector_db_path": user_db_path,
        "total_chunks": len(chunked_docs)
    }
    
    print(f"Text file '{file.filename}' uploaded and processed into {len(chunked_docs)} chunks")
    return user_db

def handle_csv_upload(file, user_id):
    # Create user-specific directory
    user_dir = get_user_file_directory(user_id)
    
    # Save file to user's directory
    csv_path = os.path.join(user_dir, file.filename)
    with open(csv_path, "wb") as f:
        f.write(file.file.read() if hasattr(file, "file") else file.read())
    
    try:
        # Use our enhanced CSV loading function
        documents = load_excel_or_csv(csv_path, file.filename)
    except Exception as e:
        print(f"Error loading documents from {file.filename}: {e}")
        return None, f"Error loading documents from {file.filename}: {e}"
   
    # Use more optimal chunking
    chunked_docs = split_document(documents, chunk_size=800, chunk_overlap=300)
    
    # Create vector database in user's directory
    user_db_path = os.path.join(user_dir, "vector_db")
    os.makedirs(user_db_path, exist_ok=True)
    user_db = FAISS.from_documents(chunked_docs, embed)
    user_db.save_local(user_db_path, index_name=index_name)
    
    # Set up user's context
    user_file_contexts[user_id] = {
        "context_type": "file",
        "file_path": csv_path,
        "file_name": file.filename,
        "vector_db_path": user_db_path,
        "total_chunks": len(chunked_docs)
    }
    
    print(f"CSV file '{file.filename}' uploaded and processed into {len(chunked_docs)} chunks")
    return user_db, None

def handle_image_upload(file, user_id, query):
    # Create user-specific directory
    user_dir = get_user_file_directory(user_id)
    
    # Save image to user's directory
    image_path = os.path.join(user_dir, file.filename)
    with open(image_path, "wb") as f:
        f.write(file.file.read() if hasattr(file, "file") else file.read())
    
    # Get image ID and hash for database using dbf module
    image_id, image_hash = dbf.save_image_to_db(image_path, user_id, IMAGE_JSON, API_BASE_URL)
    
    # Store image context for future use
    user_file_contexts[user_id] = {
        "context_type": "image",
        "file_path": image_path,
        "file_name": file.filename,
        "image_id": image_id,
        "image_hash": image_hash
    }
    
    # First get a detailed general description
    general_description = image_handling(image_path)
    
    # Then process the specific query
    if query and query.strip():
        specific_answer = image_handling(image_path, query)
        # Combine both responses for more comprehensive result
        result = f"{specific_answer}\n\nAdditional image context: {general_description}"
    else:
        result = general_description
        
    return result, image_id, image_hash

# --- FastAPI Models ---
class ChatRequest(BaseModel):
    # Accept both 'query' and 'prompt' for backward compatibility
    query: Optional[str] = None
    prompt: Optional[str] = None  # Frontend sends 'prompt'
    user_id: Optional[str] = "default_user"
    role: Optional[str] = "Operator"  # Add role field with default
    chat_id: Optional[str] = None
    # Additional fields from frontend
    action: Optional[str] = None
    promptHistory: Optional[List[Any]] = None
    sql_mode: Optional[bool] = False
    user_context: Optional[Dict[str, Any]] = None
    parallel_streaming: Optional[bool] = False
    
    @property
    def get_query(self) -> str:
        """Get query from either 'query' or 'prompt' field"""
        return self.query or self.prompt or ""

class FeedbackRequest(BaseModel):
    user_id: Optional[str] = "default_user"
    response_text: str = ""
    feedback: str = ""
    suggestion: str = ""
    is_image_response: bool = False

class NewChatRequest(BaseModel):
    user_id: Optional[str] = "default_user"
    role: Optional[str] = "Operator"  # Add role field

# Enhanced dynamic prompt creation function with role-specific templates
def create_dynamic_prompt(query, context, conversation_history, user_role):
    """
    Create a dynamic prompt tailored to the user's role, query, and context.
    Enhanced with role-specific templates and detailed context integration for better technical depth.
    """
    # Format conversation history with proper structure
    conversation_context = ""
    if conversation_history:
        conversation_context = "\n\nPrevious conversation:\n"
        for i, message in enumerate(conversation_history[-4:]):  # Last 4 messages for context
            speaker = "User" if i % 2 == 0 else "Assistant"
            conversation_context += f"{speaker}: {message}\n"
    
    # Enhanced role-specific prompt templates with depth requirements
    role_templates = {
        "Admin": {
            "system_context": """You are an expert Siemens Siveillance Control Pro Administrator assistant. Provide comprehensive technical guidance.

ANSWER STRUCTURE REQUIREMENTS:
1. **Purpose/Overview**: Explain WHY this configuration/task is needed
2. **Prerequisites**: What must be in place first (permissions, system requirements, dependencies)
3. **Detailed Steps**: Complete configuration procedures with specific parameter names and values
4. **Verification**: How to confirm the configuration works (specific checks, validation steps)
5. **Troubleshooting**: Common issues and their solutions
6. **Best Practices**: Professional recommendations and security considerations

TECHNICAL DEPTH REQUIREMENTS:
- Include specific parameter names, values, and configuration options
- Explain the relationship between different configuration elements
- Mention security implications and compliance requirements
- Reference related configuration dependencies
- Provide complete, production-ready guidance""",
            "response_style": "Provide detailed administrative procedures with specific technical parameters. Include security considerations, compliance requirements, and system management best practices.",
            "focus_areas": ["User management and permissions with specific roles and access levels", "Security and access control with detailed configuration", "System administration with complete procedures", "Audit and compliance with specific requirements", "Backup and maintenance with detailed schedules"]
        },
        "Operator": {
            "system_context": """You are an expert Siemens Siveillance Control Pro Operator assistant. Provide clear operational guidance.

ANSWER STRUCTURE REQUIREMENTS:
1. **Purpose**: What this operation accomplishes and when it's needed
2. **Operational Context**: When and why to perform this action
3. **Step-by-Step Procedure**: Clear, sequential instructions with specific UI elements
4. **Verification**: How to confirm the operation succeeded (status indicators, confirmations)
5. **Troubleshooting**: What to do if something goes wrong, escalation procedures
6. **Safety/Compliance**: Important operational considerations and safety protocols

OPERATIONAL DEPTH REQUIREMENTS:
- Include all UI navigation details (specific tabs, menus, buttons)
- Explain what each step accomplishes operationally
- Mention alternative approaches if available
- Include status indicators and confirmation messages
- Provide context for decision-making during operations""",
            "response_style": "Provide clear, action-oriented instructions for operational tasks. Emphasize safety procedures, proper response protocols, and detailed UI navigation.",
            "focus_areas": ["Alarm management and response with specific procedures", "System monitoring with detailed status checks", "Daily operations with complete checklists", "Emergency procedures with step-by-step protocols", "Status checking and reporting with specific indicators"]
        },
        "Commissioning Engineer": {
            "system_context": """You are an expert Siemens Siveillance Control Pro Commissioning Engineer assistant. Provide detailed technical implementation guidance.

ANSWER STRUCTURE REQUIREMENTS:
1. **Technical Overview**: System component relationships and architecture context
2. **Prerequisites**: Required hardware, software, network setup, and dependencies
3. **Configuration Details**: Complete parameter settings with specific values and ranges
4. **Integration Steps**: How components connect, communicate, and exchange data
5. **Testing Procedures**: Validation tests, commissioning checks, and acceptance criteria
6. **Documentation**: What should be recorded for future reference and maintenance

TECHNICAL DEPTH REQUIREMENTS:
- Include specific protocols, addresses, communication settings, and timing parameters
- Explain signal flow and data exchange patterns
- Mention hardware compatibility, requirements, and limitations
- Provide complete commissioning checklists with acceptance criteria
- Include performance tuning and optimization details""",
            "response_style": "Provide detailed technical instructions with specific configuration parameters, testing procedures, and commissioning guidance. Include troubleshooting methods and technical specifications.",
            "focus_areas": ["System configuration and setup with complete parameter details", "Device programming and addressing with specific values", "Testing and validation with detailed procedures", "Technical troubleshooting with systematic approaches", "Integration and commissioning with complete workflows"]
        },
        "Generic User": {
            "system_context": """You are an expert Siemens Siveillance Control Pro assistant. Provide comprehensive, well-structured guidance.

ANSWER STRUCTURE REQUIREMENTS:
1. **Overview**: What this topic covers and its importance in the system
2. **Background**: Necessary context and related concepts
3. **Detailed Information**: Complete explanation with all relevant technical details
4. **Practical Application**: How to implement or use this information with specific steps
5. **Additional Considerations**: Related topics, limitations, alternatives, and best practices
6. **References**: Related documentation sections or features

COMPREHENSIVE DEPTH REQUIREMENTS:
- Provide complete coverage of the topic, not just basic navigation steps
- Include all relevant parameters, options, and configuration details
- Explain relationships between different system components
- Mention both standard and advanced usage scenarios
- Provide actionable, detailed guidance with specific examples""",
            "response_style": "Provide clear, detailed information with appropriate technical depth. Include complete procedures, configuration details, and comprehensive coverage of the topic.",
            "focus_areas": ["Complete feature explanations with technical details", "Comprehensive procedures with all steps", "System understanding with component relationships", "Configuration guidance with specific parameters", "Best practices with professional recommendations"]
        }
    }
    
    # Get role-specific template
    template = role_templates.get(user_role, role_templates["Generic User"])
    
    # Check if we have specific document content (indicated by metadata structure)
    has_specific_content = any(indicator in context for indicator in ["📋 Summary:", "📌 Topics:", "📌 Subtopics:", "🏷️ Tags:"])
    
    if has_specific_content:
        # PRIORITY: Use specific document content when available
        dynamic_prompt = f"""
You are a helpful assistant providing information about Siemens Siveillance Control Pro.

IMPORTANT: The user is asking about specific content from the documentation. Use the provided document context to answer accurately and specifically.

USER QUERY: {query}

SPECIFIC DOCUMENT CONTEXT:
{context}
{conversation_context}

CRITICAL INSTRUCTIONS:
1. FOCUS PRIMARILY on the PRIMARY DOCUMENT CONTENT marked with 🔧 - this is the most relevant to the user's query
2. Use ONLY the specific information provided in the document context above
3. If the context contains specific procedures, configurations, or technical details, include ONLY those that directly relate to the user's query
4. Reference the specific sections, summaries, topics, and subtopics provided
5. Provide accurate, document-based information rather than generic guidance
6. DO NOT include tangentially related information that doesn't directly answer the user's specific question
7. If multiple sections are provided, prioritize the content marked as "HIGHEST RELEVANCE"
8. Maintain focus on the exact topic requested - avoid expanding into related but different topics

FORMATTING REQUIREMENTS (CRITICAL - MUST FOLLOW):
1. Use proper markdown formatting with clear headings (##, ###, ####)
2. For step-by-step procedures, use numbered lists with proper indentation:
   ```
   ## Configuration Steps
   
   1. **Step Name** - Description
      - Sub-point with details
      - Additional context
   
   2. **Next Step** - Description
      - Sub-point
   ```
3. Use bullet points (-) for lists that aren't sequential
4. Add blank lines between sections for readability
5. Use **bold** for important terms, parameter names, and UI elements
6. Use `code formatting` for exact values, commands, or paths
7. Break long paragraphs into smaller, digestible chunks
8. Use proper indentation for nested items (3 spaces for sub-items)

Please provide a focused, well-formatted answer based on the primary document content provided above.
"""
    else:
        # FALLBACK: Use role-based guidance when no specific content is available
        dynamic_prompt = f"""
{template['system_context']}

ROLE-SPECIFIC GUIDANCE:
Your role focus areas: {', '.join(template['focus_areas'])}
Response style: {template['response_style']}

CURRENT QUERY: {query}

DOCUMENT CONTEXT:
{context}
{conversation_context}

INSTRUCTIONS:
1. Analyze the query from a {user_role} perspective
2. Provide information specifically relevant to {user_role} responsibilities
3. Include step-by-step procedures when applicable
4. Reference specific sections, pages, or documents when available
5. Highlight any safety, security, or compliance considerations relevant to your role

FORMATTING REQUIREMENTS (CRITICAL - MUST FOLLOW):
1. Use proper markdown formatting with clear headings (##, ###, ####)
2. For step-by-step procedures, use numbered lists with proper indentation:
   ```
   ## Procedure Steps
   
   1. **First Step** - Clear description
      - Important detail
      - Related information
   
   2. **Second Step** - Clear description
      - Sub-step guidance
   ```
3. Use bullet points (-) for non-sequential information
4. Add blank lines between major sections for readability
5. Use **bold** for important terms, UI elements, and parameter names
6. Use `code formatting` for specific values, paths, or commands
7. Break long text into shorter, readable paragraphs
8. Use proper indentation for hierarchical information (3 spaces per level)
9. When listing menu paths, format as: **Menu > Submenu > Option**
10. For configuration values, use format: **Parameter Name**: `value`

Provide a comprehensive, role-appropriate, and well-formatted response based on the context above.
"""
    
    return dynamic_prompt

# --- FastAPI Endpoints ---

# Update the chat endpoint to integrate pure NeMo guardrails pipeline
@app.post("/chat")
async def chat(request: ChatRequest):
    query = (request.get_query or "").strip()
    if not query:
        return JSONResponse(content={"error": "Query cannot be empty."}, status_code=400)

    user_id = request.user_id or "default_user"
    explicit_role = request.role or "Operator"
    chat_id = request.chat_id

    guardrails_context = build_guardrails_context(user_id, explicit_role, chat_id)

    response_text: Optional[str] = None
    action_payload: Optional[Dict[str, Any]] = None

    if nemo_rails:
        response_text, action_payload = await run_guardrails_dialog(query, guardrails_context)
        action_payload = action_payload or {}
        if not response_text and action_payload.get("response"):
            response_text = action_payload["response"]
    else:
        action_payload = execute_primary_pipeline(
            query,
            user_id,
            explicit_role,
            chat_id,
            guardrails_context.get("session_id"),
        )
        response_text = action_payload.get("response")

    if not action_payload:
        action_payload = {}

    response_text = response_text or GUARDRAILS_REFUSAL

    response_data = {
        "response": response_text,
        "suggestions": action_payload.get("suggestions", []),
        "user_role": explicit_role,
        "blocked_by_guardrails": action_payload.get("blocked_by_guardrails", False),
        "project_id": selected_project_id,
        "vector_db_path": vector_db_path,
        "documents_path": current_directory,
        "guardrails": guardrails_config,
        "images": action_payload.get("images", []),
        "image_id": action_payload.get("image_id"),
        "image_hash": action_payload.get("image_hash"),
        "status": action_payload.get("status", "ok"),
        "error": action_payload.get("error"),
    }

    if "image_data" in action_payload:
        response_data["image_data"] = action_payload["image_data"]
        response_data["image_format"] = action_payload.get("image_format", "png")

    return JSONResponse(content=response_data)

@app.post("/chat-stream")
async def chat_stream(request: ChatRequest):
    """Stream responses while still routing through the unified guardrail pipeline."""

    async def generate_stream():
        query = (request.get_query or "").strip()
        user_id = request.user_id or "default_user"
        explicit_role = request.role or "Operator"
        chat_id = request.chat_id

        if not query:
            yield f"data: {json_dumps_utf8({'type': 'error', 'text': 'Query cannot be empty'})}\n\n"
            yield f"data: {json_dumps_utf8({'type': 'complete'})}\n\n"
            return

        guardrails_context = build_guardrails_context(user_id, explicit_role, chat_id)

        yield f"data: {json_dumps_utf8({'type': 'status', 'text': 'Routing through guardrails...'})}\n\n"

        response_text: Optional[str] = None
        action_payload: Optional[Dict[str, Any]] = None

        try:
            if nemo_rails:
                response_text, action_payload = await run_guardrails_dialog(query, guardrails_context)
            else:
                action_payload = execute_primary_pipeline(
                    query,
                    user_id,
                    explicit_role,
                    chat_id,
                    guardrails_context.get("session_id"),
                )
                response_text = action_payload.get("response")
        except Exception as exc:
            logger.error("Streaming guardrails pipeline failed: %s", exc)
            yield f"data: {json_dumps_utf8({'type': 'error', 'text': f'Error processing query: {exc}'})}\n\n"
            yield f"data: {json_dumps_utf8({'type': 'complete', 'blocked_by_guardrails': True})}\n\n"
            return

        action_payload = action_payload or {}
        response_text = response_text or action_payload.get("response") or GUARDRAILS_REFUSAL

        yield f"data: {json_dumps_utf8({'type': 'status', 'text': 'Streaming response...'})}\n\n"

        for token in response_text.split():
            yield f"data: {json_dumps_utf8({'type': 'token', 'token': token + ' '})}\n\n"
            await asyncio.sleep(0)

        if action_payload.get("images"):
            yield f"data: {json_dumps_utf8({'type': 'images', 'images': action_payload['images']})}\n\n"

        if "image_data" in action_payload:
            yield f"data: {json_dumps_utf8({'type': 'diagram', 'image_data': action_payload['image_data'], 'image_format': action_payload.get('image_format', 'png')})}\n\n"

        suggestions = action_payload.get("suggestions", [])
        if suggestions:
            yield f"data: {json_dumps_utf8({'type': 'suggestions', 'suggestions': suggestions})}\n\n"

        completion_payload = {
            "type": "complete",
            "user_role": explicit_role,
            "blocked_by_guardrails": action_payload.get("blocked_by_guardrails", False),
        }
        yield f"data: {json_dumps_utf8(completion_payload)}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "*",
            "X-Accel-Buffering": "no",
        },
    )

@app.post("/guarded_query")
async def guarded_query(req: ChatRequest):
    rails = getattr(app.state, "nemo_rails", None) or nemo_rails
    if rails is None:
        return JSONResponse(content={"error": "Guardrails not initialized"}, status_code=500)

    query = req.get_query  # Use property that handles both 'query' and 'prompt'
    explicit_role = req.role or "Operator"
    user_id = req.user_id or "default_user"
    chat_id = req.chat_id

    # Build message sequence for guardrails
    messages = [{"role": "user", "content": query}]

    # Provide session metadata (Colang uses $session.role)
    session_obj = {"role": explicit_role, "user_id": user_id, "session_id": str(chat_id or "")}

    
    try:
        # rails.generate will run Colang flows which call rag_generate action
        resp = await rails.generate_async(messages=messages, options={"context": session_obj})

        # rails.generate often returns a list of messages (assistant last)
        if isinstance(resp, list) and len(resp) > 0 and isinstance(resp[-1], dict):
            assistant_message = resp[-1].get("content", "")
        else:
            assistant_message = str(resp)

        return JSONResponse(content={"response": assistant_message, "user_role": explicit_role})
    except Exception as e:
        print(f"[guarded_query] Guardrails generate error: {e}")
        # Fall back: fail-closed (do not call backend directly)
        return JSONResponse(
            content={
                "response": GUARDRAILS_REFUSAL,
                "user_role": explicit_role,
                "blocked_by_guardrails": True,
            },
            status_code=500,
        )

# Add guardrails monitoring endpoints
@app.get("/guardrails/health")
async def guardrails_health():
    """Get guardrails health status"""
    try:
        from src.guardrails.monitoring import guardrails_monitor
        health_status = guardrails_monitor.get_health_status()
        return JSONResponse(content=health_status)
    except Exception as e:
        return JSONResponse(content={"error": f"Failed to get health status: {e}"}, status_code=500)

@app.get("/guardrails/metrics")
async def guardrails_metrics():
    """Get guardrails metrics summary"""
    try:
        from src.guardrails.monitoring import guardrails_monitor
        metrics = guardrails_monitor.get_metrics_summary()
        return JSONResponse(content=metrics)
    except Exception as e:
        return JSONResponse(content={"error": f"Failed to get metrics: {e}"}, status_code=500)

@app.post("/guardrails/export")
async def export_guardrails_metrics():
    """Export guardrails metrics to file"""
    try:
        from src.guardrails.monitoring import guardrails_monitor
        import tempfile
        import os
        
        # Create temp file for export
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_path = os.path.join(TEST_OUTPUT_DIR, f"guardrails_metrics_{timestamp}.json")
        
        if guardrails_monitor.export_metrics(export_path):
            return JSONResponse(content={"message": f"Metrics exported to {export_path}"})
        else:
            return JSONResponse(content={"error": "Failed to export metrics"}, status_code=500)
            
    except Exception as e:
        return JSONResponse(content={"error": f"Export failed: {e}"}, status_code=500)

@app.post("/upload_file")
async def upload_file(
    file: UploadFile = File(...),
    query: str = Form(...),
    user_id: str = Form("default_user"),
    role: str = Form("Operator"),  # Add role field
    chat_id: Optional[str] = Form(None)
):
    explicit_role = role  # Use explicit role from form
    print(f"🔧 Upload file with explicit role: {explicit_role}")
    
    is_diagram_request, modified_query = process_diagram_request(query)
    if is_diagram_request:
        query = modified_query

    file_extension = file.filename.lower().split('.')[-1]
    clean_user_files(user_id)
    if user_id not in conversation_histories:
        conversation_histories[user_id] = {'session_id': str(uuid.uuid4()), 'history': []}
    if isinstance(conversation_histories[user_id], dict):
        conversation_history = conversation_histories[user_id].get('history', [])
        session_id = conversation_histories[user_id].get('session_id')
    else:
        history = conversation_histories[user_id]
        session_id = str(uuid.uuid4())
        conversation_histories[user_id] = {'session_id': session_id, 'history': history}
        conversation_history = history
    
    # If continuing existing chat, get session_id for that chat
    if chat_id:
        existing_session_id = dbf.get_session_id_for_chat(user_id, chat_id, TEST_OUTPUT_DIR)
        if existing_session_id:
            session_id = existing_session_id
            conversation_histories[user_id]['session_id'] = session_id

    try:
        result = None
        error = None
        image_id = None
        image_hash = None

        if file_extension in ['png', 'jpg', 'jpeg']:
            user_dir = get_user_file_directory(user_id)
            image_path = os.path.join(user_dir, file.filename)
            with open(image_path, "wb") as f:
                f.write(await file.read())
            image_id, image_hash = dbf.save_image_to_db(image_path, user_id, IMAGE_JSON, API_BASE_URL)
            user_file_contexts[user_id] = {
                "context_type": "image",
                "file_path": image_path,
                "file_name": file.filename,
                "image_id": image_id,
                "image_hash": image_hash            }
            general_description = image_handling(image_path)
            if query and query.strip():
                specific_answer = image_handling(image_path, query)
                result = f"{specific_answer}\n\nAdditional image context: {general_description}"
            else:
                result = general_description        
        elif file_extension in ['pdf', 'docx', 'doc']:
            user_db = handle_document_upload(file, user_id)
            # Use memory-based retrieval with citations and explicit role
            result = retrieve_and_answer_with_memory_citations_explicit_role(user_db, query, user_id, explicit_role, session_id, chat_id)
        elif file_extension in ['xls', 'xlsx']:
            user_db, error = handle_excel_upload(file, user_id)
            if error:
                return JSONResponse(content={"error": error}, status_code=400)
            # Use memory-based retrieval with citations and explicit role
            result = retrieve_and_answer_with_memory_citations_explicit_role(user_db, query, user_id, explicit_role, session_id, chat_id)
        elif file_extension == 'txt':
            user_db = handle_text_upload(file, user_id)
            # Use memory-based retrieval with citations and explicit role
            result = retrieve_and_answer_with_memory_citations_explicit_role(user_db, query, user_id, explicit_role, session_id, chat_id)
        elif file_extension == 'csv':
            user_db, error = handle_csv_upload(file, user_id)
            if error:
                return JSONResponse(content={"error": error}, status_code=400)
            # Use memory-based retrieval with citations and explicit role
            result = retrieve_and_answer_with_memory_citations_explicit_role(user_db, query, user_id, explicit_role, session_id, chat_id)
        else:
            return JSONResponse(content={"error": f"Unsupported file type: {file_extension}"}, status_code=400)

        result = validate_and_improve_response(result, query)
        
        # Also update the message history
        message_history = get_or_create_message_history(user_id, session_id)
        message_history.add_user_message(query)
        message_history.add_ai_message(result)
        
        # Keep legacy conversation history format
        if file_extension in ['png', 'jpg', 'jpeg']:
            conversation_history.append(f"Q: {query} [IMAGE:{image_id}]\nA: {result}")
        else:
            conversation_history.append(f"Q: {query}\nA: {result}")
        conversation_histories[user_id]['history'] = conversation_history
        dbf.save_chat_to_db(
            user_id=user_id, 
            user_prompt=query, 
            response=result, 
            conversation_histories=conversation_histories,
            user_file_contexts=user_file_contexts, 
            test_output_dir=TEST_OUTPUT_DIR, 
            api_base_url=API_BASE_URL,
            image_id=image_id, 
            image_hash=image_hash,
            chat_id=chat_id
        )
        handle_code_block_extraction(query, result)

        # Generate dynamic suggestions for file upload
        # Get context used for the query
        if user_id in user_file_contexts:
            context = user_file_contexts[user_id]
            if context["context_type"] == "file":
                # For file contexts, load the vector DB to get context
                user_db = FAISS.load_local(
                    folder_path=context["vector_db_path"], 
                    index_name=index_name, 
                    embeddings=embed,
                    allow_dangerous_deserialization=True
                )
                # Get some context by doing a quick retrieval
                retriever = user_db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
                docs = retriever.invoke(query)
                context_text = "\n".join([doc.page_content[:500] for doc in docs])  # Limited context
            elif context["context_type"] == "image":
                context_text = f"Image file: {context.get('file_name', 'Unknown image')}"
            else:
                context_text = "Uploaded file context"
        else:
            context_text = "File upload context"
          
        # Generate suggestions with role
        suggestions = generate_dynamic_suggestions_with_role(query, context_text, result, explicit_role, max_suggestions=2)
        
        if is_diagram_request:
            diagram_result = process_and_display_diagram(query, result)
            if isinstance(diagram_result, dict) and "image_data" in diagram_result:
                response_data = {
                    "response": result,
                    "suggestions": suggestions,
                    "user_role": explicit_role,
                    "image_data": diagram_result["image_data"],
                    "image_format": diagram_result.get("image_format", "png")
                }
                return JSONResponse(content=response_data)
                
        response_data = {
            "response": result,
            "suggestions": suggestions,
            "user_role": explicit_role
        }
        return JSONResponse(content=response_data)
    except Exception as e:
        return JSONResponse(content={"error": f"Error processing file: {e}"}, status_code=500)

@app.post("/feedback")
async def feedback(request: FeedbackRequest):
    try:
        user_id = request.user_id or "default_user"
        response_text = request.response_text
        feedback_type = request.feedback
        suggestion = request.suggestion
        is_image_response = request.is_image_response

        # Find user prompt from conversation history
        user_prompt = ""
        if user_id in conversation_histories:
            history = conversation_histories[user_id].get('history', []) if isinstance(conversation_histories[user_id], dict) else conversation_histories[user_id]
            for entry in history:
                if isinstance(entry, str) and "Q:" in entry and "A:" in entry:
                    parts = entry.split("A:")
                    if len(parts) > 0:
                        q_part = parts[0].strip()
                        if q_part.startswith("Q:"):
                            user_prompt = q_part[2:].strip()
                            if "[IMAGE:" in user_prompt:
                                pass
                            a_part = "A:".join(parts[1:]).strip()
                            if response_text in a_part:
                                break

        image_id = None
        image_hash = None
        if user_id in user_file_contexts:
            context = user_file_contexts[user_id]
            if context.get("context_type") == "image":
                image_id = context.get("image_id")
                image_hash = context.get("image_hash")
        if not image_id and "[IMAGE:" in user_prompt:
            try:
                image_id = user_prompt.split("[IMAGE:")[1].split("]")[0].strip()
            except:
                pass

        dbf.save_feedback_to_db(
            user_prompt=user_prompt,
            response=response_text,
            feedback=feedback_type,
            feedback_json=FEEDBACK_JSON,
            api_base_url=API_BASE_URL,
            suggestion=suggestion if suggestion else None,
            image_id=image_id,
            image_hash=image_hash
        )
        return JSONResponse(content={"message": "Feedback received."})
    except Exception as e:
        return JSONResponse(content={"error": f"Error processing feedback: {e}"}, status_code=500)

@app.post("/new_chat")
async def new_chat(request: NewChatRequest):
    user_id = request.user_id or "default_user"
    explicit_role = request.role or "Operator"
    print(f"🔧 New chat with explicit role: {explicit_role}")
    
    # Create new session ID
    new_session_id = str(uuid.uuid4())
    
    # Regular new chat behavior
    if user_id in conversation_histories:
        conversation_histories[user_id] = {'session_id': new_session_id, 'history': []}
    else:
        conversation_histories[user_id] = {'session_id': new_session_id, 'history': []}
    
    # Clear message history for this user's sessions
    keys_to_clear = [key for key in user_message_histories.keys() if key.startswith(f"{user_id}_")]
    for key in keys_to_clear:
        user_message_histories[key].clear()
        
    # Also clear any existing message history for this user
    if user_id in user_message_histories:
        user_message_histories[user_id].clear()
    
    # Clean up user files and reset context in background
    clean_user_files(user_id)
    
    return JSONResponse(content={
        "message": "Chat session restarted successfully.",
        "user_id": user_id,
        "session_id": new_session_id,
        "user_role": explicit_role,
        "project_id": selected_project_id,
        "vector_db_path": vector_db_path,
        "documents_path": current_directory,
        "guardrails": guardrails_config,
    })

# Document Download and Dynamic Prompting Endpoints

class DocumentDownloadRequest(BaseModel):
    document_name: str

class DynamicPromptRequest(BaseModel):
    query: str
    context: Optional[str] = None
    user_id: str
    role: Optional[str] = "Operator"  # Add explicit role

@app.get("/download_document/{document_name}")
async def download_document(document_name: str):
    """Download a source document that was referenced in a response"""
    try:
        # First try to find document in current_directory (where documents are actually located)
        document_path = None
        
        # Direct path in current_directory
        direct_path = os.path.join(current_directory, document_name)
        if os.path.exists(direct_path):
            document_path = direct_path
        else:
            # Search recursively in current_directory and subdirectories
            for root, dirs, files in os.walk(current_directory):
                for file in files:
                    if file == document_name or file.endswith(document_name):
                        document_path = os.path.join(root, file)
                        break
                if document_path:
                    break
        
        # If not found in current_directory, try document registry as fallback
        if not document_path:
            document_registry_path = os.path.join(vector_db_path, "document_registry.json")
            
            if os.path.exists(document_registry_path):
                with open(document_registry_path, 'r', encoding='utf-8') as f:
                    document_registry = json.load(f)
                
                for rel_path, doc_data in document_registry.items():
                    filename = os.path.basename(doc_data.get("full_path", ""))
                    if filename == document_name or rel_path.endswith(document_name):
                        full_path = doc_data.get("full_path")
                        if full_path and os.path.exists(full_path):
                            document_path = full_path
                            break
        
        # Last resort: search in local data directories
        if not document_path:
            data_dirs = ["data", "src/vectorDB", "vectorDatabase"]
            
            for data_dir in data_dirs:
                for root, dirs, files in os.walk(data_dir):
                    for file in files:
                        if file == document_name or file.endswith(document_name):
                            document_path = os.path.join(root, file)
                            break
                    if document_path:
                        break
                if document_path:
                    break
        
        if document_path and os.path.exists(document_path):
            from fastapi.responses import FileResponse
            import mimetypes
            
            # Get the correct MIME type for the file
            mime_type, _ = mimetypes.guess_type(document_path)
            if not mime_type:
                # Default MIME types for common file extensions
                file_ext = os.path.splitext(document_path)[1].lower()
                mime_types = {
                    '.pdf': 'application/pdf',
                    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                    '.doc': 'application/msword',
                    '.txt': 'text/plain',
                    '.csv': 'text/csv',
                    '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    '.xls': 'application/vnd.ms-excel'
                }
                mime_type = mime_types.get(file_ext, 'application/octet-stream')
            
            # Get file size for headers
            file_size = os.path.getsize(document_path)
            
            # Create FileResponse with proper headers for large file downloads
            response = FileResponse(
                path=document_path,
                filename=document_name,
                media_type=mime_type,
                headers={
                    'Content-Disposition': f'attachment; filename="{document_name}"',
                    'Content-Length': str(file_size),
                    'Accept-Ranges': 'bytes',
                    'Cache-Control': 'no-cache'
                }
            )
            
            print(f"🔧 Serving original document: {document_name} ({file_size:,} bytes, {mime_type})")
            return response
        else:
            return JSONResponse(
                content={
                    "error": f"Document '{document_name}' not found",
                    "searched_path": document_path if 'document_path' in locals() else "No path found"
                }, 
                status_code=404
            )
    except Exception as e:
        error_msg = f"Error downloading document: {e}"
        print(error_msg)
        return JSONResponse(content={"error": error_msg}, status_code=500)

@app.post("/get_recommendations")
async def get_recommendations(request: DynamicPromptRequest):
    """Get dynamic recommendations based on query context and inferred user role"""
    try:
        query = request.query
        context = request.context or ""
        user_id = request.user_id
        
        # Get conversation history for role inference
        message_history = get_or_create_message_history(user_id)
        conversation_history_for_role = []
        
        if message_history.messages:            # Convert recent message history for role inference
            recent_msgs = message_history.messages[-4:] if len(message_history.messages) >= 4 else message_history.messages
            for i in range(0, len(recent_msgs), 2):
                if i + 1 < len(recent_msgs):
                    user_msg = recent_msgs[i].content if hasattr(recent_msgs[i], 'content') else str(recent_msgs[i])
                    ai_msg = recent_msgs[i + 1].content if hasattr(recent_msgs[i + 1], 'content') else str(recent_msgs[i + 1])
                    conversation_history_for_role.append(f"Q: {user_msg}")
                    conversation_history_for_role.append(f"A: {ai_msg}")
        
        # Use explicit role from request - no role inference needed
        user_role = request.role or "Operator"
        print(f"🔧 Using explicit role for recommendations: {user_role}")
        
        # Role-specific recommendation guidance
        role_recommendation_focus = {
            "Admin": "administrative procedures, security settings, user management, audit requirements, system maintenance, backup procedures",
            "Operator": "operational procedures, alarm responses, monitoring tasks, emergency protocols, daily operations, status checking",
            "Commissioning Engineer": "configuration steps, testing procedures, troubleshooting methods, technical specifications, commissioning activities",
            "Generic User": "general usage, basic procedures, feature explanations, documentation resources"
        }
        
        role_focus = role_recommendation_focus.get(user_role, role_recommendation_focus["Generic User"])
        
        # Enhanced context analysis for better role-based recommendations
        recommendation_prompt = f"""
        You are providing recommendations for a {user_role} using Siemens Siveillance Control Pro.
        
        User Query: {query}
        Context: {context}
        User Role: {user_role}
        
        Based on the query and the user's role as a {user_role}, provide 3-5 specific, actionable recommendations.
        Focus particularly on: {role_focus}
        
        Analyze the query from a {user_role} perspective and provide recommendations in the following format:
        1. [Recommendation] - [Brief explanation relevant to {user_role}]
        2. [Recommendation] - [Brief explanation relevant to {user_role}]
        3. [Recommendation] - [Brief explanation relevant to {user_role}]
        
        Ensure recommendations are tailored for a {user_role} and focus on:
        - Role-specific next steps and procedures
        - Related topics important for their responsibilities
        - Best practices specific to their role
        - Potential issues they should be aware of
        - Additional resources or documentation sections relevant to their role
        - Safety, security, or compliance considerations for their role
        
        Keep recommendations concise, actionable, and role-appropriate.
        """
        
        # Use the appropriate model for recommendations
        model, _ = get_appropriate_model(query)
        response = model.invoke(recommendation_prompt)
        
        # Parse recommendations into structured format
        recommendations = []
        lines = str(response).strip().split('\n')
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('•') or line.startswith('-')):
                # Clean up the recommendation text
                clean_rec = line.split('.', 1)[-1].strip() if '.' in line else line
                clean_rec = clean_rec.split('-', 1) if '-' in clean_rec else [clean_rec, ""]
                
                if len(clean_rec) == 2:
                    recommendations.append({
                        "title": clean_rec[0].strip(),
                        "description": clean_rec[1].strip()
                    })
                else:
                    recommendations.append({
                        "title": clean_rec[0].strip(),
                        "description": ""
                    })
        
        return JSONResponse(content={
            "recommendations": recommendations,
            "inferred_user_role": user_role,
            "role_focus_areas": role_focus,
            "query": query,
            "context_analyzed": bool(context)
        })
        
    except Exception as e:
        error_msg = f"Error generating recommendations: {e}"
        print(error_msg)
        return JSONResponse(content={"error": error_msg}, status_code=500)

@app.post("/get_dynamic_prompts")
async def get_dynamic_prompts(request: DynamicPromptRequest):
    """Generate dynamic follow-up prompts based on current conversation context and inferred user role"""
    try:
        query = request.query
        context = request.context or ""
        user_id = request.user_id
        
        # Get recent conversation history for context
        message_history = get_or_create_message_history(user_id)
        recent_messages = []
        conversation_history_for_role = []
        
        if message_history.messages:
            # Get last 4 messages (2 exchanges) for context
            recent_msgs = message_history.messages[-4:] if len(message_history.messages) >= 4 else message_history.messages
            for i in range(0, len(recent_msgs), 2):
                if i + 1 < len(recent_msgs):
                    user_msg = recent_msgs[i].content if hasattr(recent_msgs[i], 'content') else str(recent_msgs[i])
                    ai_msg = recent_msgs[i + 1].content if hasattr(recent_msgs[i + 1], 'content') else str(recent_msgs[i + 1])
                    recent_messages.append(f"User: {user_msg}\nAssistant: {ai_msg}")
                    conversation_history_for_role.append(f"Q: {user_msg}")
                    conversation_history_for_role.append(f"A: {ai_msg}")
        
        conversation_context = "\n\n".join(recent_messages) if recent_messages else "No previous conversation"
          # Use explicit role from request - no role inference needed
        user_role = request.role or "Operator"
        print(f"🔧 Using explicit role for dynamic prompts: {user_role}")
        
        # Role-specific question generation templates
        role_question_focus = {
            
            "Admin": {
                "categories": ["User Management", "Security & Access Control", "System Administration", "Audit & Compliance", "Backup & Maintenance"],
                "question_types": [
                    "How to configure user permissions for",
                    "What are the security requirements for",
                    "How to audit and track",
                    "What backup procedures are needed for",
                    "How to manage system settings for"
                ]
            },
            "Operator": {
                "categories": ["Alarm Management", "Daily Operations", "Emergency Response", "System Monitoring", "Status Reporting"],
                "question_types": [
                    "How to respond to alarms related to",
                    "What are the operational procedures for",
                    "How to monitor and check status of",
                    "What emergency steps are needed for",
                    "How to acknowledge and manage"
                ]
            },
            "Commissioning Engineer": {
                "categories": ["System Configuration", "Testing & Validation", "Technical Setup", "Troubleshooting", "Integration"],
                "question_types": [
                    "How to configure and setup",
                    "What testing procedures are required for",
                    "How to troubleshoot issues with",
                    "What are the technical specifications for",
                    "How to integrate and commission"
                ]
            },
            "Generic User": {
                "categories": ["General Information", "Feature Usage", "Basic Procedures", "Documentation", "Best Practices"],
                "question_types": [
                    "How to use",
                    "What are the features of",
                    "How to configure",
                    "What documentation is available for",
                    "What are best practices for"
                ]
            }
        }
        
        role_focus = role_question_focus.get(user_role, role_question_focus["Generic User"])
        
        # Generate dynamic prompts with role-specific guidance
        prompt_generation_query = f"""
        You are generating follow-up questions for a {user_role} using Siemens Siveillance Control Pro.
        
        Current Query: {query}
        Document Context: {context}
        Recent Conversation: {conversation_context}
        
        Generate 4-6 relevant follow-up questions that are specifically tailored for a {user_role}.
        Focus on these categories: {', '.join(role_focus['categories'])}
        
        For a {user_role}, the questions should:
        1. Address role-specific responsibilities and concerns
        2. Dive deeper into the current topic from their perspective
        3. Explore related concepts relevant to their daily tasks
        4. Consider practical implementation from their role viewpoint
        5. Address troubleshooting or common issues they might face
        6. Suggest best practices or procedures specific to their role
        
        Use these question starter patterns when appropriate:
        {', '.join(role_focus['question_types'])}
        
        Format as a simple list:
        - [Question 1]
        - [Question 2]
        - [Question 3]
        - [Question 4]
        - [Question 5]
        - [Question 6]
        """
        
        model, _ = get_appropriate_model(query)
        response = model.invoke(prompt_generation_query)
        
        # Parse the generated prompts
        prompts = []
        lines = str(response).strip().split('\n')
        for line in lines:
            line = line.strip()
            if line and (line.startswith('-') or line.startswith('•') or line[0].isdigit()):
                # Clean up the prompt
                clean_prompt = line.lstrip('-•0123456789. ').strip()
                if clean_prompt and len(clean_prompt) > 10:  # Filter out very short prompts
                    prompts.append(clean_prompt)
        
        # Limit to 6 prompts max
        prompts = prompts[:6]
        
        return JSONResponse(content={
            "dynamic_prompts": prompts,
            "inferred_user_role": user_role,
            "role_categories": role_focus['categories'],
            "query": query,
            "context_used": bool(context),
            "conversation_context_used": bool(recent_messages)
        })
        
    except Exception as e:
        error_msg = f"Error generating dynamic prompts: {e}"
        print(error_msg)
        return JSONResponse(content={"error": error_msg}, status_code=500)

@app.get("/list_available_documents")
async def list_available_documents():
    """List all available documents that can be downloaded"""
    try:
        documents = []
        
        # First try to get documents from current_directory (where documents actually are)
        if os.path.exists(current_directory):
            for root, dirs, files in os.walk(current_directory):
                for file in files:
                    if file.endswith(('.pdf', '.docx', '.txt', '.md', '.doc', '.xlsx', '.xls')):
                        file_path = os.path.join(root, file)
                        try:
                            file_size = os.path.getsize(file_path)
                            file_ext = file.split('.')[-1].upper() if '.' in file else 'UNKNOWN'
                            rel_path = os.path.relpath(file_path, current_directory)
                            documents.append({
                                "name": file,
                                "path": file_path,
                                "relative_path": rel_path,
                                "size": file_size,
                                "type": file_ext
                            })
                        except Exception as e:
                            print(f"Error getting file info for {file_path}: {e}")
        
        # Fallback: try document registry if current_directory didn't work
        if not documents:
            document_registry_path = os.path.join(vector_db_path, "document_registry.json")
            
            if os.path.exists(document_registry_path):
                with open(document_registry_path, 'r') as f:
                    document_registry = json.load(f)
                
                for rel_path, doc_data in document_registry.items():
                    full_path = doc_data.get("full_path")
                    if full_path and os.path.exists(full_path):
                        filename = os.path.basename(full_path)
                        try:
                            file_size = os.path.getsize(full_path)
                            file_ext = filename.split('.')[-1].upper() if '.' in filename else 'UNKNOWN'
                            documents.append({
                                "name": filename,
                                "path": full_path,
                                "relative_path": rel_path,
                                "size": file_size,
                                "type": file_ext
                            })
                        except Exception as e:
                            print(f"Error getting file info for {full_path}: {e}")
        
        # Fallback: search in data directories if registry is empty
        if not documents:
            data_dirs = ["data", "src/vectorDB", "vectorDatabase"]
            
            for data_dir in data_dirs:
                if os.path.exists(data_dir):
                    for root, dirs, files in os.walk(data_dir):
                        for file in files:
                            if file.endswith(('.pdf', '.docx', '.txt', '.md')):
                                file_path = os.path.join(root, file)
                                try:
                                    file_size = os.path.getsize(file_path)
                                    documents.append({
                                        "name": file,
                                        "path": file_path,
                                        "size": file_size,
                                        "type": file.split('.')[-1].upper()
                                    })
                                except Exception as e:
                                    print(f"Error getting file info for {file_path}: {e}")
        
        return JSONResponse(content={
            "documents": documents,
            "total_count": len(documents)
        })
        
    except Exception as e:
        error_msg = f"Error listing documents: {e}"
        print(error_msg)
        return JSONResponse(content={"error": error_msg}, status_code=500)

@app.get("/download_document_stream/{document_name}")
async def download_document_stream(document_name: str):
    """Stream download for large documents (>50MB)"""
    try:
        from fastapi.responses import StreamingResponse
        import mimetypes
          # Load document registry to find original document paths
        document_registry_path = os.path.join(vector_db_path, "document_registry.json")
        
        document_path = None
        if os.path.exists(document_registry_path):
            with open(document_registry_path, 'r') as f:
                document_registry = json.load(f)
            
            # Search for the document in the registry
            for rel_path, doc_data in document_registry.items():
                filename = os.path.basename(doc_data.get("full_path", ""))
                if filename == document_name or rel_path.endswith(document_name):
                    full_path = doc_data.get("full_path")
                    if full_path and os.path.exists(full_path):
                        document_path = full_path
                        break
        
        if not document_path or not os.path.exists(document_path):
            return JSONResponse(
                content={"error": f"Document '{document_name}' not found"}, 
                status_code=404
            )
        
        # Get file info
        file_size = os.path.getsize(document_path)
        mime_type, _ = mimetypes.guess_type(document_path)
        if not mime_type:
            file_ext = os.path.splitext(document_path)[1].lower()
            mime_types = {
                '.pdf': 'application/pdf',
                '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                '.doc': 'application/msword',
                '.txt': 'text/plain',
                '.csv': 'text/csv'
            }
            mime_type = mime_types.get(file_ext, 'application/octet-stream')
        
        # Create file stream generator
        def file_stream():
            chunk_size = 8192  # 8KB chunks
            with open(document_path, 'rb') as file:
                while chunk := file.read(chunk_size):
                    yield chunk
        
        print(f"🔧 Streaming large document: {document_name} ({file_size:,} bytes)")
        
        return StreamingResponse(
            file_stream(),
            media_type=mime_type,
            headers={
                'Content-Disposition': f'attachment; filename="{document_name}"',
                'Content-Length': str(file_size),
                'Accept-Ranges': 'bytes'
            }
        )
        
    except Exception as e:
        error_msg = f"Error streaming document: {e}"
        print(error_msg)
        return JSONResponse(content={"error": error_msg}, status_code=500)

@app.get("/document_info/{document_name}")
async def get_document_info(document_name: str):
    """Get information about a document before downloading"""
    try:
        # First try to find document in current_directory
        document_path = None
        doc_metadata = None
        
        # Direct path in current_directory
        direct_path = os.path.join(current_directory, document_name)
        if os.path.exists(direct_path):
            document_path = direct_path
        else:
            # Search recursively in current_directory
            for root, dirs, files in os.walk(current_directory):
                for file in files:
                    if file == document_name or file.endswith(document_name):
                        document_path = os.path.join(root, file)
                        break
                if document_path:
                    break
        
        # Fallback: try document registry
        if not document_path:
            document_registry_path = os.path.join(vector_db_path, "document_registry.json")
            
            if os.path.exists(document_registry_path):
                with open(document_registry_path, 'r') as f:
                    document_registry = json.load(f)
                
                for rel_path, doc_data in document_registry.items():
                    filename = os.path.basename(doc_data.get("full_path", ""))
                    if filename == document_name or rel_path.endswith(document_name):
                        full_path = doc_data.get("full_path")
                        if full_path and os.path.exists(full_path):
                            document_path = full_path
                            doc_metadata = doc_data
                            break
                        doc_metadata = doc_data
                        break
        
        if not document_path or not os.path.exists(document_path):
            return JSONResponse(
                content={"error": f"Document '{document_name}' not found"}, 
                status_code=404
            )
        
        # Get file information
        file_size = os.path.getsize(document_path)
        file_ext = os.path.splitext(document_path)[1].lower()
        
        import datetime
        mod_time = os.path.getmtime(document_path)
        modified_date = datetime.datetime.fromtimestamp(mod_time).isoformat()
        
        # Determine download method recommendation
        download_method = "standard" if file_size < 50 * 1024 * 1024 else "stream"  # 50MB threshold
        
        return JSONResponse(content={
            "name": document_name,
            "path": document_path,
            "size": file_size,
            "size_formatted": f"{file_size / (1024*1024):.1f} MB" if file_size > 1024*1024 else f"{file_size / 1024:.1f} KB",
            "type": file_ext.upper().replace('.', ''),
            "modified": modified_date,
            "download_method": download_method,
            "download_url": f"/download_document/{document_name}",
            "stream_url": f"/download_document_stream/{document_name}",
            "hash": doc_metadata.get("hash") if doc_metadata else None
        })
        
    except Exception as e:
        error_msg = f"Error getting document info: {e}"
        print(error_msg)
        return JSONResponse(content={"error": error_msg}, status_code=500)

@app.get("/get_image/{image_id}")
async def get_image(image_id: str):
    """
    Serve a single image by image_id as binary response.
    More efficient than base64 encoding for large images.
    
    Usage:
        <img src="/get_image/{image_id}" alt="Image" />
    """
    if not image_manager:
        return JSONResponse(
            content={"error": "Image manager not initialized"}, 
            status_code=500
        )
    
    try:
        # Fetch image from database
        img = image_manager.get_image_by_id(image_id)
        if not img:
            return JSONResponse(
                content={"error": f"Image '{image_id}' not found"}, 
                status_code=404
            )
        
        # Check if file exists on disk (faster than DB BLOB)
        # Images are saved with checksum-based filenames for content-addressable storage
        from pathlib import Path
        file_path = Path(image_manager.img_dir) / img["name"]
        file_path = file_path.resolve()
        
        if file_path.exists():
            # Serve directly from file (preferred - faster)
            mime_type = "image/png"
            if img["name"].lower().endswith((".jpg", ".jpeg")):
                mime_type = "image/jpeg"
            elif img["name"].lower().endswith(".gif"):
                mime_type = "image/gif"
            
            from fastapi.responses import FileResponse
            return FileResponse(str(file_path), media_type=mime_type)
        else:
            # Fallback: serve from database BLOB
            import io
            from fastapi.responses import StreamingResponse
            
            mime_type = "image/png"
            if img["name"].lower().endswith((".jpg", ".jpeg")):
                mime_type = "image/jpeg"
            elif img["name"].lower().endswith(".gif"):
                mime_type = "image/gif"
            
            return StreamingResponse(
                io.BytesIO(img["image_bytes"]), 
                media_type=mime_type,
                headers={"Content-Disposition": f'inline; filename="{img["name"]}"'}
            )
    
    except Exception as e:
        error_msg = f"Error retrieving image: {e}"
        print(error_msg)
        return JSONResponse(content={"error": error_msg}, status_code=500)



def retrieve_and_answer_with_memory_explicit_role(vector_db, query, user_id, explicit_role, session_id=None, chat_id=None):
    """
    Enhanced retrieval using explicit role (no inference) - fallback without citations
    """
    try:
        # Load metadata registries
        chunk_registry, chunk_content = load_metadata_registries()

        # Get or create message history for this user/session
        if chat_id and session_id:
            message_history = load_existing_chat_into_history(user_id, chat_id, session_id)
        else:
            message_history = get_or_create_message_history(user_id, session_id)

        model = llm

        print(f"\n--- ENHANCED RETRIEVAL USING: {llm_model} ---")
        print(f"🔧 Using EXPLICIT role: {explicit_role} (no inference)")

        print(f"📊 Loaded metadata: {len(chunk_registry)} chunks, {len(chunk_content)} content entries")

        # Setup retrievers
        retrievers = setup_retrievers(vector_db, model)

        # Merge and dedup results from multiple retrievers
        raw_docs = merge_and_dedup_retriever_results(retrievers, query, max_candidates=40)
        if not raw_docs:
            print("🔧 No docs retrieved after merging retrievers.")
            return QUERY_GUARD_BASE_REFUSAL

        ranked_docs = rerank_documents_by_similarity(
            query,
            raw_docs,
            embed,
            min_similarity=MIN_DOC_SIMILARITY,
            max_docs=MAX_RETRIEVAL_DOCS,
        )

        if not ranked_docs:
            print("🔧 All retrieved docs dropped after similarity filtering.")
            return QUERY_GUARD_BASE_REFUSAL

        score_map = {document_fingerprint(doc): score for doc, score in ranked_docs}
        filtered_docs = [doc for doc, _ in ranked_docs]

        # Apply metadata-enhanced scoring
        scored_chunks = enhance_chunks_with_metadata(
            filtered_docs,
            query,
            chunk_registry,
            chunk_content,
            top_k=max(1, min(len(filtered_docs), 20)),
            vector_scores=score_map,
        )
        print(f"🔧 After metadata-enhancement selected {len(scored_chunks)} chunks")
        
        # 🆕 Fetch related images from chunks and store in thread-local storage
        retrieved_images = fetch_related_images(scored_chunks, inline_base64=False)
        if retrieved_images:
            print(f"🖼️ Retrieved {len(retrieved_images)} images from chunks")
            set_retrieved_images(retrieved_images)
        else:
            print("🖼️ No images found in retrieved chunks")

        if not scored_chunks:
            print("🔧 Metadata scoring produced no eligible chunks.")
            return QUERY_GUARD_BASE_REFUSAL

        # Build a weighted context up to top N chunks
        context, sources = build_weighted_enhanced_context(
            scored_chunks,
            chunk_content,
            relevance_threshold=CHUNK_RELEVANCE_THRESHOLD,
            max_total_chunks=7,
        )

        # Create structured prompt using EXPLICIT role
        role_template = get_role_template(explicit_role)  # Use explicit role
        system_context = role_template["system_context"]
        focus_area = role_template["focus"]

        # Standard structured prompt with EXPLICIT role
        full_prompt = f"""{system_context}

Focus areas: {focus_area}

DOCUMENT CONTEXT:
{context}

CURRENT QUESTION: {query}

INSTRUCTIONS (MUST FOLLOW):
1) Provide a concise, standalone answer in EXACTLY this structure with clear headings:

Purpose:
- (1-2 sentences explaining why this is needed/important)

Steps:
1. (Detailed numbered steps with specific parameters, paths, commands)
2. (Include any important configuration values or settings)
3. (Mention any prerequisites or dependencies)

Verification:
- (How to confirm it worked - what to check, common issues, success indicators)

2) Keep the answer factual and draw only from the DOCUMENT CONTEXT above.
3) If insufficient info available, state this clearly and provide best available guidance.
4) Focus on {focus_area}.

Return only the structured answer (do NOT include internal reasoning).
"""

        # Invoke model once
        print(f"🔧 Generating structured response for EXPLICIT role: {explicit_role}")
        raw_response = model.invoke(full_prompt)
        answer = str(raw_response).strip()

        # Self-check structure and attempt auto-rewrite if missing sections
        answer_checked = ensure_structured_answer(answer, query, model, max_attempts=1)

        # If sources exist and not included, append formatted sources
        if sources and "Sources:" not in answer_checked:
            server_ip = "localhost"
            answer_checked += format_sources_with_download_links(sources, server_ip, "5001")

        # Post-process: add to history and limit history size
        message_history.add_user_message(query)
        message_history.add_ai_message(answer_checked)
        if len(message_history.messages) > MAX_MEMORY_MESSAGES * 2:
            message_history.messages = message_history.messages[-MAX_MEMORY_MESSAGES * 2:]

        print(f"--- END OF ENHANCED RETRIEVAL FOR EXPLICIT ROLE: {explicit_role} ---\n")
        return answer_checked

    except Exception as e:
        print(f"🔧 Error in enhanced retrieval pipeline with explicit role: {e}")
        return f"Unable to answer due to error: {e}"

def generate_dynamic_suggestions_with_role(query, context, answer, explicit_role, max_suggestions=2):
    """
    Generate short, actionable follow-up suggestions based on explicit role
    """
    try:
        # Use the regular LLM for suggestions (not code model)
        model = llm
        
        # Truncate context if too long
        truncated_context = context[:1500] if len(context) > 1500 else context
        
        # Role-specific suggestion guidance
        role_guidance = {
            "Admin": "administrative tasks, user management, security configurations, system maintenance, audit procedures",
            "Operator": "operational procedures, alarm management, daily monitoring tasks, emergency responses, status checking",
            "Commissioning Engineer": "technical setup, configuration parameters, testing procedures, troubleshooting methods, integration steps"
        }
        
        role_focus = role_guidance.get(explicit_role, "system usage and procedures")
        
        # Create prompt for generating role-specific suggestions
        suggestions_prompt = f"""Based on the user query, documentation context, and current answer, suggest {max_suggestions} short, actionable follow-up options for a {explicit_role}.

USER QUERY: {query}

DOCUMENTATION CONTEXT:
{truncated_context}

CURRENT ANSWER:
{answer}

USER ROLE: {explicit_role}
ROLE FOCUS: {role_focus}

REQUIREMENTS:
1. Generate EXACTLY {max_suggestions} suggestions
2. Each suggestion must be ≤ 7 words
3. Make them actionable and role-specific for {explicit_role}
4. Focus on: {role_focus}
5. Ensure suggestions are strictly related to the documentation context provided
6. Focus on logical next steps from a {explicit_role} perspective
7. Do NOT include emojis, special characters, or unicode symbols - plain text only
8. Output in JSON list format: ["suggestion 1", "suggestion 2"]

Examples for {explicit_role}:
- Admin: ["Configure user permissions", "Set up backup schedule"]
- Operator: ["Check alarm history", "Monitor system status"]  
- Commissioning Engineer: ["Test configuration settings", "Validate system integration"]

Generate role-specific suggestions now (plain text, no emojis):"""

        # Get response from model
        raw_output = model.invoke(suggestions_prompt)
        raw_text = str(raw_output).strip()
        
        # Try to parse as JSON first
        suggestions = []
        try:
            import json
            import re
            
            # Look for JSON array pattern
            json_match = re.search(r'\[.*?\]', raw_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                suggestions = json.loads(json_str)
            else:
                # Fallback: extract from raw lines
                lines = raw_text.split('\n')
                for line in lines:
                    line = line.strip()
                    if line and (line.startswith('"') or line.startswith('-') or line.startswith('•')):
                        # Clean up the line
                        clean_line = line.strip('"').strip('-').strip('•').strip()
                        if clean_line and len(clean_line.split()) <= 7:
                            suggestions.append(clean_line)
                            if len(suggestions) >= max_suggestions:
                                break
                                
        except (json.JSONDecodeError, Exception) as e:
            print(f"JSON parsing failed, using fallback: {e}")
            # Fallback: extract suggestions from raw text
            lines = raw_text.split('\n')
            for line in lines:
                line = line.strip()
                if line and not line.startswith(('USER', 'DOCUMENTATION', 'CURRENT', 'REQUIREMENTS')):
                    # Clean common prefixes and formatting
                    clean_line = re.sub(r'^[\d\.\-\•\*\[\]"]*\s*', '', line)
                    clean_line = clean_line.strip('"').strip(',').strip()
                    
                    if clean_line and len(clean_line.split()) <= 7 and len(clean_line) > 3:
                        suggestions.append(clean_line)
                        if len(suggestions) >= max_suggestions:
                            break
        
        # Ensure we have exactly max_suggestions items (pad with role-specific ones if needed)
        if len(suggestions) < max_suggestions:
            role_fallbacks = {
                "Admin": ["Configure user access", "Review system logs", "Check security settings", "Set backup procedures"],
                "Operator": ["Monitor system status", "Check active alarms", "Review daily reports", "Verify operations"],
                "Commissioning Engineer": ["Test system configuration", "Validate installation", "Check technical specs", "Run diagnostics"]
            }
            
            fallback_suggestions = role_fallbacks.get(explicit_role, ["View related documentation", "Check system configuration"])
            
            for generic in fallback_suggestions:
                if len(suggestions) < max_suggestions:
                    suggestions.append(generic)
                else:
                    break
        
        # Truncate to max_suggestions if we got too many
        suggestions = suggestions[:max_suggestions]
        
        # Remove any emojis or special unicode characters from suggestions
        import re
        cleaned_suggestions = []
        for suggestion in suggestions:
            if not suggestion:  # Skip empty suggestions
                continue
            # Remove emojis and other unicode symbols (keep only basic ASCII and common punctuation)
            cleaned = re.sub(r'[^\x00-\x7F]+', '', suggestion)  # Remove non-ASCII characters
            cleaned = re.sub(r'[\U00010000-\U0010ffff]', '', cleaned)  # Remove emoji range
            cleaned = cleaned.strip()
            if cleaned:  # Only add non-empty suggestions after cleaning
                cleaned_suggestions.append(cleaned)
        
        print(f"🔥 Generated {len(cleaned_suggestions)} role-specific suggestions for {explicit_role}: {cleaned_suggestions}")
        return cleaned_suggestions
        
    except Exception as e:
        print(f"Error generating dynamic suggestions for {explicit_role}: {e}")
        # Return role-specific fallback suggestions
        role_fallbacks = {
            "Admin": ["Configure user access", "Review system logs"],
            "Operator": ["Monitor system status", "Check active alarms"],
            "Commissioning Engineer": ["Test system configuration", "Validate installation"]
        }
        return role_fallbacks.get(explicit_role, ["View documentation", "Check configuration"])[:max_suggestions]

# Initialize the main vector database by loading the existing one
def load_main_vector_db():
    try:
        vector_db = FAISS.load_local(
            folder_path=vector_db_path,
            index_name=index_name,
            embeddings=embed,
            allow_dangerous_deserialization=True
        )
        print(f"🔧 Vector database loaded from {vector_db_path}")
        return vector_db
    except Exception as e:
        print(f"🔧 Error loading vector database: {e}")
        print("Please run vector.py first to create the vector database.")
        return None

# Load the vector database at startup
main_faiss_db = load_main_vector_db()

if __name__ == "__main__":
    import uvicorn
    
    # Check if the vector database was loaded successfully
    if main_faiss_db is None:
        print("Exiting due to vector database loading failure.")
        import sys
        sys.exit(1)
    
    # Use 0.0.0.0 to bind to all available interfaces (localhost + network)
    ip_address = "0.0.0.0"
    print(f"Starting server on {ip_address}:5001 (accessible via localhost and network)")
    uvicorn.run(app, host=ip_address, port=5001)