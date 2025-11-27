import os
import sys
import json
import time
import re
import hashlib
import logging
import threading
import pickle
import uuid
from typing import List, Dict, Tuple, Optional, Any, Set
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Add project root to sys.path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vectordb_build.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# =============================================================================
# IMPORTS - Unstructured.io and LangChain
# =============================================================================

try:
    from unstructured.partition.pdf import partition_pdf
    from unstructured.documents.elements import (
        Title, NarrativeText, ListItem, Table, Image as UnstructuredImage,
        Header, Footer, Text, Element
    )
    UNSTRUCTURED_AVAILABLE = True
    logger.info("[OK] Unstructured.io loaded successfully")
except ImportError as e:
    UNSTRUCTURED_AVAILABLE = False
    logger.warning(f"[WARN] Unstructured.io not available: {e}. Falling back to PyPDF.")

# LangChain imports
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# BM25 for hybrid search
try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
    logger.info("[OK] BM25 loaded successfully")
except ImportError:
    BM25_AVAILABLE = False
    logger.warning("[WARN] BM25 not available. Hybrid search will be disabled.")

# Local imports
try:
    from image_manager import ImageManager
    from document_structure_extractor import DocumentStructureExtractor, DocumentStructure
except ImportError:
    from src.vectorDB.image_manager import ImageManager
    from src.vectorDB.document_structure_extractor import DocumentStructureExtractor, DocumentStructure


# =============================================================================
# DATA CLASSES - New Optimized Schema
# =============================================================================

@dataclass
class ImageMetadata:
    """Metadata for an extracted image."""
    image_id: str
    name: str
    summary: str
    page_number: int
    file_path: str = ""


@dataclass
class ChunkMetadata:
    """
    Optimized metadata schema for BM25 + FlashRank Reranking.
    Follows Zero-Empty Policy - all fields must have meaningful values.
    """
    # === IDENTIFIERS ===
    chunk_id: str                    # "doc_75d8c84f_chunk42"
    doc_id: str                      # "doc_75d8c84f"
    faiss_id: int = 0                # Integer index for FAISS
    
    # === DOCUMENT CONTEXT ===
    doc_title: str = ""              # "Siveillance Control Pro MP3.2 Commissioning Guide"
    doc_type: str = ""               # "Commissioning Guide"
    page_number: int = 0             # 39
    rel_path: str = ""               # Relative path: "data/Control Pro/ControlPro_documents/file.pdf"
    
    # === SEMANTIC METADATA (NEVER empty - Zero-Empty Policy) ===
    section_heading: str = ""        # "5.2.1 Linking Alarm Devices to Address Objects"
    summary: str = ""                # "Procedure for linking alarm devices..."
    topics: List[str] = field(default_factory=list)      # ["Address Object Configuration", ...]
    subtopics: List[str] = field(default_factory=list)   # ["CSV Import Wizard", ...]
    tags: List[str] = field(default_factory=list)        # ["CSV", "Import", "ExternalID", ...]
    
    # === BM25 OPTIMIZATION ===
    rich_context: str = ""           # Concatenated metadata for BM25 search
    
    # === CHUNK POSITION (for windowing) ===
    chunk_index: int = 0             # 42
    total_chunks: int = 0            # 520
    content_length: int = 0          # Character count
    
    # === IMAGE ASSOCIATIONS ===
    images: List[Dict[str, str]] = field(default_factory=list)  # [{image_id, caption}]
    
    # === TIMESTAMPS ===
    created_at: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass  
class DocumentMetadata:
    """Document-level metadata structure."""
    doc_id: str
    title: str
    rel_path: str
    doc_type: str
    version: str
    total_pages: int
    total_chunks: int
    doc_summary: str
    hash: str
    last_modified: float
    last_processed: float
    filename: str
    file_size: int
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# CONFIGURATION MANAGER
# =============================================================================

class ConfigManager:
    """Centralized configuration management."""
    
    def __init__(self, config_path: str = None):
        self.config_path = config_path or self._find_config_file()
        self.config = self._load_config()
        self._print_config_summary()
    
    def _find_config_file(self) -> str:
        """Locate configuration file."""
        candidates = [
            Path(__file__).resolve().parents[1] / "config" / "Control_Pro_config.json",
            Path.cwd() / "src" / "config" / "Control_Pro_config.json",
            Path.cwd() / "config" / "Control_Pro_config.json",
        ]
        
        for candidate in candidates:
            if candidate.exists():
                logger.info(f"[OK] Config found: {candidate}")
                return str(candidate)
        
        logger.warning("[WARN] Config not found, using defaults")
        return ""
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file."""
        if not self.config_path or not os.path.exists(self.config_path):
            return self._get_default_config()
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Config load error: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration."""
        return {
            "project_settings": {
                "current_directory": "C:\\Project\\ControlPro\\gitlab-profile\\ProSecGPT_Main\\data\\Control Pro\\ControlPro_documents",
                "vector_db_path": "C:\\Project\\ControlPro\\gitlab-profile\\ProSecGPT_Main\\vectorDatabase\\Control Pro"
            },
            "llm_config": {
                "model_name": "mistral-nemo:latest",
                "base_url": "http://172.17.16.39:11434"
            },
            "retrieval_config": {
                "embeddings_model": "mxbai-embed-large:latest",
                "default_chunk_size": 2500,
                "default_chunk_overlap": 400
            },
            "ingestion_config": {
                "pdf_parser": "unstructured",
                "chunk_size": 2500,
                "chunk_overlap": 400,
                "min_chunk_size": 150,
                "chunk_target_size": 2000,    # NEW: Hybrid semantic target
                "chunk_max_size": 4000,       # NEW: Hybrid semantic max
                "metadata_max_workers": 12    # NEW: Parallel workers (8-16)
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get config value with nested key support."""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def _print_config_summary(self):
        """Print configuration summary."""
        print(f"\n{'='*60}")
        print("[CONFIG] ProSecGPT VectorDB Builder v2.0 Configuration")
        print(f"{'='*60}")
        print(f"[DOCS] Documents: {self.get('project_settings.current_directory')}")
        print(f"[VDDB] Vector DB: {self.get('project_settings.vector_db_path')}")
        print(f"[OLLAMA] Ollama: {self.get('llm_config.base_url')}")
        print(f"[LLM] Model: {self.get('llm_config.model_name')}")
        print(f"[PARSER] Parser: {self.get('ingestion_config.pdf_parser', 'unstructured')}")
        print(f"{'='*60}\n")


# =============================================================================
# ZERO-EMPTY METADATA GENERATOR
# =============================================================================

class ZeroEmptyMetadataGenerator:
    """
    LLM-based metadata generator with Zero-Empty Policy.
    All fields MUST have meaningful values - synthesize if not found.
    """
    
    # Siemens Control Pro topic taxonomy for accurate classification
    TOPIC_TAXONOMY = {
        "System Administration": ["User Management", "Permissions", "Licensing", "Backup", "Database"],
        "Alarm Management": ["Alarm Devices", "Alarm Routing", "Acknowledgment", "Escalation", "Priorities"],
        "Address Objects": ["Site Hierarchy", "Linking", "Import/Export", "Configuration", "CSV"],
        "Integration": ["Video", "Fire Systems", "Access Control", "Third-Party", "OIS", "BACnet"],
        "Operations": ["Monitoring", "Incident Response", "Reporting", "Logging", "Events"],
        "Configuration": ["System Settings", "Templates", "Profiles", "Parameters", "Properties"],
        "Commissioning": ["Installation", "Initial Setup", "Testing", "Validation", "Deployment"],
        "Security": ["Authentication", "Encryption", "Certificates", "Network Security", "IT Security"],
        "Client Installation": ["Workstation", "Client Setup", "Requirements", "Network"],
        "SDK/API": ["Message API", "Interface", "Development", "Integration", "Protocols"]
    }
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.num_workers = config.get("ingestion_config.metadata_max_workers", 12)
        
        # Create LLM POOL - one instance per worker thread for TRUE parallel processing
        self.llm_pool = self._create_llm_pool()
        
        logger.info(f"[OK] Created LLM pool with {len(self.llm_pool)} instances for parallel metadata generation")
    
    def _create_llm_pool(self) -> List[OllamaLLM]:
        """
        Create pool of independent LLM instances for parallel processing.
        
        Each worker thread gets its own LLM instance = NO shared locks = TRUE parallel!
        """
        pool = []
        for i in range(self.num_workers):
            llm = OllamaLLM(
                model=self.config.get("llm_config.model_name", "mistral-nemo:latest"),
                base_url=self.config.get("llm_config.base_url", "http://172.17.16.39:11434"),
                temperature=0.0,  # Deterministic for consistency
                num_ctx=4096,
                timeout=120
            )
            pool.append(llm)
        return pool
    
    def get_llm(self, worker_id: int) -> OllamaLLM:
        """
        Get LLM instance for a specific worker thread.
        
        Maps worker_id to LLM in pool (with wraparound if workers > pool size).
        """
        return self.llm_pool[worker_id % len(self.llm_pool)]
    
    def _init_llm(self) -> OllamaLLM:
        """DEPRECATED: Use get_llm(worker_id) instead for parallel processing."""
        # Kept for backward compatibility, but use pool in generate_metadata
        return self.llm_pool[0]
    
    def generate_metadata(
        self, 
        chunk_text: str, 
        doc_title: str,
        doc_type: str,
        page_number: int,
        chunk_index: int,
        section_heading: str = "",
        is_front_matter: bool = False,
        front_matter_type: str = "",
        worker_id: int = 0
    ) -> Dict[str, Any]:
        """
        Generate metadata for a chunk using LLM with Zero-Empty Policy.
        
        IMPORTANT: section_heading is provided from DocumentStructureExtractor.
        Parent_section has been removed to reduce noise.
        LLM only generates summary, topics, subtopics, tags.
        
        Args:
            worker_id: Thread worker ID (0-11) for selecting LLM from pool.
                      Enables true parallel processing via independent LLM instances.
        """
        
        # Prepare compact text for prompt
        compact_text = re.sub(r'\s+', ' ', chunk_text).strip()
        snippet = compact_text[:2500]
        
        prompt = self._build_focused_prompt(
            snippet, doc_title, doc_type, page_number, 
            section_heading, is_front_matter
        )
        
        try:
            t0 = time.time()
            llm = self.get_llm(worker_id)  # Get worker-specific LLM instance
            response = llm.invoke(prompt)
            elapsed = time.time() - t0
            logger.debug(f"[Worker {worker_id}] LLM metadata generation took {elapsed:.2f}s")
            
            # Parse response
            metadata = self._parse_llm_response(response, chunk_text)
            
            # CRITICAL: Use structure-extracted fields (100% accurate)
            metadata["section_heading"] = section_heading
            
            # For front matter, use specific type
            if is_front_matter:
                metadata["section_heading"] = front_matter_type or "Front Matter"
            
            # Apply Zero-Empty Policy for LLM-generated fields only
            metadata = self._enforce_zero_empty_focused(metadata, chunk_text, doc_title, doc_type)
            
            # Build rich_context for BM25
            metadata["rich_context"] = self._build_rich_context(metadata)
            
            return metadata
            
        except Exception as e:
            logger.error(f"LLM metadata generation failed: {e}")
            metadata = self._create_fallback_metadata(chunk_text, doc_title, doc_type)
            metadata["section_heading"] = section_heading
            return metadata
    
    def _build_focused_prompt(
        self, 
        text: str, 
        doc_title: str, 
        doc_type: str, 
        page_number: int,
        section_heading: str,
        is_front_matter: bool = False
    ) -> str:
        """
        Build focused metadata extraction prompt.
        DOES NOT ask for section_heading or parent_section - those come from structure extractor.
        Only extracts: summary, topics, subtopics, tags (with noise filtering).
        """
        
        context_type = "Front Matter" if is_front_matter else "Technical Content"
        
        return f"""You are a technical documentation metadata extractor for Siemens Siveillance Control Pro security systems.

CRITICAL RULE: NO FIELD CAN BE EMPTY. Extract specific, accurate information from the text.

DOCUMENT CONTEXT:
- Document: {doc_title}
- Type: {doc_type}
- Page: {page_number}
- Section: {section_heading}
- Content Type: {context_type}

TEXT TO ANALYZE:
\"\"\"{text}\"\"\"

Extract the following metadata. EVERY FIELD MUST HAVE A VALUE:

1. "summary": (REQUIRED - 50-150 words)
   - Write 2-3 complete sentences describing what this section covers
   - Be SPECIFIC: mention exact procedures, parameters, UI elements discussed
   - Include: What the user will learn, key actions, important settings
   - NEVER be vague like "This section covers..." - be concrete
   - If text discusses specific features, name them explicitly

2. "topics": (EXACTLY 3-5 items)
   - Select from this FIXED taxonomy based on content:
     * System Administration (users, permissions, licenses, backup)
     * Alarm Management (alarms, priorities, acknowledgment, routing)
     * Address Objects (sites, linking, hierarchy, CSV import)
     * Integration (video, fire, access control, OIS, BACnet)
     * Operations (monitoring, incidents, logging, events)
     * Configuration (settings, templates, profiles, parameters)
     * Commissioning (installation, setup, testing, deployment)
     * Security (authentication, encryption, certificates)
     * Client Installation (workstation setup, requirements)
     * SDK/API (development, interfaces, protocols)
   - Choose topics that ACTUALLY match the text content
   - NEVER guess from document title - analyze the actual text

3. "subtopics": (EXACTLY 3-6 items)
   - Specific procedures, features, or concepts mentioned IN THE TEXT
   - Examples: "License Key Activation", "VIService Configuration", "CSV Import Wizard"
   - Must be MENTIONED or DISCUSSED in the text
   - Be specific, not generic

4. "tags": (EXACTLY 8-15 items, NO NOISE)
   - Technical terms actually present in text
   - Include: Product names (Control Pro, SiPass, FS20)
   - Include: Acronyms (OIS, VIS, BACnet, SDK, API)
   - Include: File types (.xml, .csv, .json)
   - Include: UI elements, field names, parameters
   - EXCLUDE: Document IDs (like A6V11339011), language codes (en--), generic words (end, the, and)
   - EXCLUDE: Footer text and metadata
   - ONLY include terms that appear 2+ times or are core technical terms

OUTPUT FORMAT - Valid JSON only, no markdown:
{{
  "summary": "...",
  "topics": ["...", "...", "..."],
  "subtopics": ["...", "...", "..."],
  "tags": ["...", "...", "...", "...", "...", "...", "...", "..."]
}}"""

    def _build_zero_empty_prompt(
        self, 
        text: str, 
        doc_title: str, 
        doc_type: str, 
        page_number: int,
        prev_heading: str,
        parent_from_hierarchy: str = "",
        section_num: str = ""
    ) -> str:
        """Build the Zero-Empty metadata extraction prompt."""
        
        # Build parent section hint
        parent_hint = ""
        if parent_from_hierarchy:
            parent_hint = f"\n- Parent Section (from TOC): {parent_from_hierarchy}"
        if section_num:
            parent_hint += f"\n- Current Section Number: {section_num}"
        
        return f"""You are a technical documentation metadata extractor for Siemens Siveillance Control Pro.

CRITICAL RULE: NO FIELD CAN BE EMPTY. If information is not explicitly in the text, you MUST synthesize a reasonable value based on context.

DOCUMENT CONTEXT:
- Document: {doc_title}
- Type: {doc_type}
- Page: {page_number}
- Previous Section: {prev_heading or "Start of document"}{parent_hint}

TEXT TO ANALYZE:
\"\"\"{text}\"\"\"

Extract the following metadata. EVERY FIELD MUST HAVE A VALUE:

1. "section_heading": 
   - Look for numbered headings like "5.2 VIService" or "3.1.2 Creating Objects"
   - If found, use the section title AFTER the number
   - If NOT found: Synthesize from content (e.g., "Configuring Alarm Devices")
   - Format: Title Case, 3-8 words (no section number)
   - NEVER return empty string

2. "parent_section":
   - This is the PARENT chapter/section, NOT "{doc_type}"
   - Look for references like "Chapter 5", "Section 3.2", etc.
   - If text is about "5.2.1 Creating Services", parent is "5.2 VIService"
   - If text is about "3.1 Data Sources", parent is "3 Using Concepts for Detector Import"
   - Use hierarchical numbering: for section X.Y.Z, parent is X.Y
   - {"Use provided parent: " + parent_from_hierarchy if parent_from_hierarchy else "Synthesize from content structure"}
   - Format: "X.Y Section Title" (include the number)
   - NEVER just return "{doc_type}" unless truly at document root

3. "summary":
   - Write 2-3 complete sentences describing what this section covers
   - Include: What procedures/concepts are explained, key parameters, important actions
   - Must be 50-150 words
   - NEVER be vague - be specific and technical
   - NEVER return empty string

4. "topics": (MINIMUM 3, MAXIMUM 5)
   - High-level categories from: System Administration, Alarm Management, Address Objects,
     Integration, Operations, Configuration, Commissioning, Security, Client Installation, SDK/API
   - Must relate to actual content
   - NEVER return empty array

5. "subtopics": (MINIMUM 3, MAXIMUM 6)
   - Specific procedures, features, or concepts mentioned
   - Examples: "CSV Import Wizard", "User Permission Setup", "Alarm Priority Configuration"
   - Be specific, not generic
   - NEVER return empty array

6. "tags": (MINIMUM 8, MAXIMUM 15)
   - Technical terms, acronyms, product names, parameters, commands
   - Include: File types (.xml, .csv), UI elements, field names, error codes
   - Siemens-specific: Siveillance, Control Pro, SiPass, FS20, OIS, BACnet
   - NEVER return empty array

OUTPUT FORMAT - Valid JSON only, no markdown:
{{
  "section_heading": "...",
  "parent_section": "...",
  "summary": "...",
  "topics": ["...", "...", "..."],
  "subtopics": ["...", "...", "..."],
  "tags": ["...", "...", "...", "...", "...", "...", "...", "..."]
}}"""

    def _parse_llm_response(self, response: str, chunk_text: str) -> Dict[str, Any]:
        """Parse JSON from LLM response with robust extraction."""
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from response
            start = response.find('{')
            end = response.rfind('}')
            
            if start != -1 and end != -1:
                try:
                    return json.loads(response[start:end+1])
                except:
                    pass
            
            return {}
    
    def _enforce_zero_empty_focused(
        self, 
        metadata: Dict[str, Any], 
        chunk_text: str,
        doc_title: str,
        doc_type: str
    ) -> Dict[str, Any]:
        """
        Enforce Zero-Empty Policy for LLM-generated fields ONLY.
        section_heading and parent_section are already set from structure extractor.
        """
        
        # Summary - create from first sentences if empty
        if not metadata.get("summary") or len(metadata.get("summary", "")) < 50:
            metadata["summary"] = self._synthesize_summary(chunk_text)
        
        # Topics - extract from taxonomy if empty
        if not metadata.get("topics") or len(metadata.get("topics", [])) < 3:
            metadata["topics"] = self._extract_topics(chunk_text, doc_type)
        
        # Subtopics - extract from text if empty  
        if not metadata.get("subtopics") or len(metadata.get("subtopics", [])) < 3:
            metadata["subtopics"] = self._extract_subtopics(chunk_text)
        
        # Tags - extract technical terms if empty
        if not metadata.get("tags") or len(metadata.get("tags", [])) < 8:
            existing_tags = metadata.get("tags", [])
            metadata["tags"] = self._extract_tags(chunk_text, existing_tags)
        
        # Ensure arrays are lists
        for field in ["topics", "subtopics", "tags"]:
            if not isinstance(metadata.get(field), list):
                metadata[field] = []
        
        # Deduplicate and limit
        metadata["topics"] = list(dict.fromkeys(metadata["topics"]))[:5]
        metadata["subtopics"] = list(dict.fromkeys(metadata["subtopics"]))[:6]
        metadata["tags"] = list(dict.fromkeys(metadata["tags"]))[:15]
        
        return metadata

    def _enforce_zero_empty(
        self, 
        metadata: Dict[str, Any], 
        chunk_text: str,
        doc_title: str,
        doc_type: str,
        parent_from_hierarchy: str = "",
        section_num: str = ""
    ) -> Dict[str, Any]:
        """
        Enforce Zero-Empty Policy - ensure all fields have meaningful values.
        Uses document hierarchy for accurate parent_section.
        """
        
        # Section heading - synthesize if empty
        if not metadata.get("section_heading"):
            metadata["section_heading"] = self._synthesize_heading(chunk_text, doc_type)
        
        # Parent section - use hierarchy first, then synthesize
        if not metadata.get("parent_section") or metadata.get("parent_section") == doc_type:
            if parent_from_hierarchy:
                # Use the hierarchy-derived parent
                metadata["parent_section"] = parent_from_hierarchy
            elif section_num:
                # Derive from section number
                parts = section_num.split('.')
                if len(parts) > 1:
                    # For 5.2.1, try to get 5.2 or 5 as parent
                    parent_num = '.'.join(parts[:-1])
                    metadata["parent_section"] = f"{parent_num} {metadata.get('section_heading', 'Section')}"
                else:
                    # Top level section
                    metadata["parent_section"] = f"Chapter {section_num}"
            else:
                # Try to extract from text
                metadata["parent_section"] = self._extract_parent_section(chunk_text, doc_type)
        
        # Summary - create from first sentences if empty
        if not metadata.get("summary") or len(metadata.get("summary", "")) < 50:
            metadata["summary"] = self._synthesize_summary(chunk_text)
        
        # Topics - extract from taxonomy if empty
        if not metadata.get("topics") or len(metadata.get("topics", [])) < 3:
            metadata["topics"] = self._extract_topics(chunk_text, doc_type)
        
        # Subtopics - extract from text if empty  
        if not metadata.get("subtopics") or len(metadata.get("subtopics", [])) < 3:
            metadata["subtopics"] = self._extract_subtopics(chunk_text)
        
        # Tags - extract technical terms if empty
        if not metadata.get("tags") or len(metadata.get("tags", [])) < 8:
            existing_tags = metadata.get("tags", [])
            metadata["tags"] = self._extract_tags(chunk_text, existing_tags)
        
        # Ensure arrays are lists
        for field in ["topics", "subtopics", "tags"]:
            if not isinstance(metadata.get(field), list):
                metadata[field] = []
        
        # Deduplicate and limit
        metadata["topics"] = list(dict.fromkeys(metadata["topics"]))[:5]
        metadata["subtopics"] = list(dict.fromkeys(metadata["subtopics"]))[:6]
        metadata["tags"] = list(dict.fromkeys(metadata["tags"]))[:15]
        
        return metadata
    
    def _extract_parent_section(self, text: str, doc_type: str) -> str:
        """Extract parent section from text content."""
        # Look for section references in text
        patterns = [
            r'(?:Chapter|Section)\s+(\d+(?:\.\d+)*)\s*[:\-]?\s*([^\n]+)',
            r'^(\d+(?:\.\d+)*)\s+([A-Z][^\n]+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.MULTILINE)
            if match:
                section_num = match.group(1)
                section_title = match.group(2).strip()[:50]
                return f"{section_num} {section_title}"
        
        # Look for "see section X.Y" references
        see_match = re.search(r'see\s+(?:section|chapter)\s+(\d+(?:\.\d+)*)', text, re.IGNORECASE)
        if see_match:
            return f"Section {see_match.group(1)}"
        
        # Default to chapter based on content analysis
        return self._infer_chapter_from_content(text, doc_type)
    
    def _infer_chapter_from_content(self, text: str, doc_type: str) -> str:
        """Infer chapter/section from content keywords."""
        text_lower = text.lower()
        
        # Chapter mapping based on typical Control Pro documentation structure
        chapter_map = {
            ("license", "activation", "license key"): "3 Licenses",
            ("version", "about"): "4 Checking Version",
            ("process", "viservice", "visession", "daemon"): "5 Monitoring and Configuration of Processes",
            ("oauth", "sign-on", "sso"): "6 Configuring Single Sign-On",
            ("system option",): "7 System Options",
            ("outgoing", "interface list"): "8 Outgoing Interface List",
            ("detector", "data import", "concept"): "9 Using Concepts for Detector Data Import",
            ("export", "import", "data package"): "10 Data Export and Import",
            ("address object", "excel"): "11 Address Object Export and Import",
            ("external program",): "12 Completing Data User",
            ("retention", "policy"): "13 Configuring Data Retention Policy",
            ("layout", "custom"): "14 Custom Layout",
            ("osm", "map", "openstreetmap"): "15 Integrating Cost Free Map Data",
            ("spell", "spellcheck"): "16 Spellchecker",
            ("statistic", "report"): "17 Statistics and Reports",
            ("health", "monitor"): "18 Monitoring System Health",
            ("printer", "cups", "print"): "19 Setting up Printer Environment",
            ("jre", "java", "expiration"): "20 Security Warning: JRE Expiration",
            ("safety", "target reader"): "2 Safety",
            ("about this guide",): "1 About this Guide",
        }
        
        for keywords, chapter in chapter_map.items():
            if any(kw in text_lower for kw in keywords):
                return chapter
        
        # Fallback
        return f"Chapter (from {doc_type})"
    
    def _synthesize_heading(self, text: str, doc_type: str) -> str:
        """Synthesize a section heading from text content."""
        lines = text.split('\n')
        
        # Look for potential headings (short lines, no period)
        for line in lines[:10]:
            line = line.strip()
            if 10 < len(line) < 80 and not line.endswith('.') and '...' not in line:
                # Clean and title-case
                heading = re.sub(r'^\d+\.?\d*\.?\s*', '', line)  # Remove numbering
                if heading:
                    return heading[:60]
        
        # Synthesize from key terms
        key_patterns = [
            (r'\b(configur\w+)\b', "Configuring"),
            (r'\b(install\w+)\b', "Installing"),
            (r'\b(creat\w+)\b', "Creating"),
            (r'\b(set\w*up)\b', "Setting Up"),
            (r'\b(troubleshoot\w+)\b', "Troubleshooting"),
            (r'\b(manag\w+)\b', "Managing"),
        ]
        
        for pattern, prefix in key_patterns:
            match = re.search(pattern, text[:500], re.IGNORECASE)
            if match:
                # Find the object being configured
                words = text[match.end():match.end()+50].split()[:3]
                obj = " ".join([w for w in words if w[0].isupper()][:2])
                if obj:
                    return f"{prefix} {obj}"
        
        return f"{doc_type} Content"
    
    def _synthesize_summary(self, text: str) -> str:
        """Create a summary from the first meaningful sentences."""
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Filter out short sentences and TOC lines
        meaningful = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent) > 40 and '......' not in sent and not sent.startswith('Page'):
                meaningful.append(sent)
                if len(' '.join(meaningful)) > 150:
                    break
        
        if meaningful:
            return ' '.join(meaningful[:3])
        
        # Fallback: first 200 chars
        return text[:200].strip() + "..."
    
    def _extract_topics(self, text: str, doc_type: str) -> List[str]:
        """Extract topics based on taxonomy matching."""
        text_lower = text.lower()
        topics = []
        
        # Match against taxonomy
        for topic, keywords in self.TOPIC_TAXONOMY.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    topics.append(topic)
                    break
        
        # Add doc_type as a topic
        if doc_type and doc_type not in topics:
            topics.append(doc_type)
        
        # Ensure minimum 3
        if len(topics) < 3:
            topics.extend(["Documentation", "Configuration", "System"])
        
        return list(dict.fromkeys(topics))[:5]
    
    def _extract_subtopics(self, text: str) -> List[str]:
        """Extract specific subtopics from text."""
        subtopics = []
        
        # Look for capitalized phrases (likely feature/procedure names)
        cap_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b'
        matches = re.findall(cap_pattern, text)
        
        for match in matches:
            if 10 < len(match) < 50 and match not in subtopics:
                subtopics.append(match)
                if len(subtopics) >= 6:
                    break
        
        # Add action phrases
        action_patterns = [
            r'((?:Configure|Create|Set|Define|Import|Export)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
        ]
        
        for pattern in action_patterns:
            matches = re.findall(pattern, text)
            subtopics.extend(matches[:3])
        
        return list(dict.fromkeys(subtopics))[:6]
    
    def _extract_tags(self, text: str, existing: List[str]) -> List[str]:
        """Extract technical tags from text with noise filtering."""
        tags = list(existing) if existing else []
        
        # Noise patterns to exclude
        NOISE_PATTERNS = [
            r'^A6V\d+.*',      # Document IDs
            r'^en--',          # Language codes
            r'^(end|the|and|or|a|an|to|from|for)$',  # Generic words
            r'^\d+$',          # Pure numbers
            r'^_+$',           # Underscores only
            r'^\s*$',          # Whitespace only
        ]
        
        # Technical terms (CamelCase)
        camel_case = re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b', text)
        tags.extend([t for t in camel_case if not any(re.match(p, t, re.IGNORECASE) for p in NOISE_PATTERNS)])
        
        # Acronyms (2-6 uppercase letters, but not generic)
        acronyms = re.findall(r'\b[A-Z]{2,6}\b', text)
        generic_acronyms = {'THE', 'AND', 'FOR', 'NOT', 'ALL', 'BUT', 'CAN', 'HAD', 'HAS', 'HIS', 'HOW', 'ITS', 'MAY', 'NEW', 'NOW', 'OLD', 'OUR', 'OUT', 'OWN', 'SAY', 'SHE', 'TOO', 'TWO', 'USE', 'WAY', 'WHO', 'WHY', 'YES', 'YOU', 'ARE', 'WAS', 'ARE', 'BE', 'DO', 'GO', 'IF', 'IN', 'IS', 'IT', 'NO', 'OF', 'ON', 'SO', 'UP', 'US', 'EN'}
        tags.extend([a for a in acronyms if a not in generic_acronyms])
        
        # File extensions
        extensions = re.findall(r'\.\w{2,4}\b', text)
        tags.extend(extensions)
        
        # Siemens-specific terms
        siemens_terms = ['Siveillance', 'Control Pro', 'SiPass', 'FS20', 'OIS', 'BACnet', 'MP3.2', 'MP3.1', 'VIService', 'VISession', 'VIRuntime']
        for term in siemens_terms:
            if term.lower() in text.lower():
                tags.append(term)
        
        # Parameters and field names (word followed by colon or equals)
        params = re.findall(r'\b(\w+)(?::|=|\.)', text)
        tags.extend([p for p in params[:5] if len(p) > 3 and not any(re.match(pn, p, re.IGNORECASE) for pn in NOISE_PATTERNS)])
        
        # Deduplicate and clean
        clean_tags = []
        seen = set()
        for tag in tags:
            tag = tag.strip('.,;:()[]{}').strip()
            
            # Skip if matches noise patterns
            if any(re.match(p, tag, re.IGNORECASE) for p in NOISE_PATTERNS):
                continue
            
            if tag and len(tag) > 1 and tag.lower() not in seen:
                clean_tags.append(tag)
                seen.add(tag.lower())
        
        return clean_tags[:15]
    
    def _build_rich_context(self, metadata: Dict[str, Any]) -> str:
        """
        Build rich_context field for BM25 search optimization.
        This concatenates all metadata into a dense searchable block.
        Excludes parent_section (removed from schema).
        """
        parts = [
            metadata.get("section_heading", ""),
            metadata.get("summary", ""),
            " ".join(metadata.get("topics", [])),
            " ".join(metadata.get("subtopics", [])),
            " ".join(metadata.get("tags", []))
        ]
        
        # Join with separator for BM25
        rich = " | ".join([p for p in parts if p])
        
        return rich
    
    def _create_fallback_metadata(
        self, 
        chunk_text: str, 
        doc_title: str, 
        doc_type: str
    ) -> Dict[str, Any]:
        """Create fallback metadata when LLM fails."""
        return {
            "section_heading": self._synthesize_heading(chunk_text, doc_type),
            "parent_section": doc_type,
            "summary": self._synthesize_summary(chunk_text),
            "topics": self._extract_topics(chunk_text, doc_type),
            "subtopics": self._extract_subtopics(chunk_text),
            "tags": self._extract_tags(chunk_text, []),
            "rich_context": ""
        }


# =============================================================================
# HYBRID SEMANTIC + SIZE CHUNKING ENGINE
# =============================================================================

class HybridSemanticChunker:
    """
    Hybrid Semantic + Size Chunking Engine for Option A.
    
    Philosophy: Respect document structure FIRST, then apply soft size limits.
    
    4-Layer Strategy:
    1. STRUCTURE DETECTION: Identify tables, procedures, warnings, code
    2. SEMANTIC BOUNDARIES: Split at sections, paragraphs, not char count
    3. SIZE MANAGEMENT: Target 2000, Max 4000, Min: NONE
    4. SMART FILTERING: Keep all meaningful content, remove only noise
    """
    
    def __init__(self, config: ConfigManager):
        self.config = config
        
        # Configuration
        self.target_size = config.get("ingestion_config.chunk_target_size", 2000)
        self.max_size = config.get("ingestion_config.chunk_max_size", 4000)
        self.overlap_size = config.get("ingestion_config.chunk_overlap", 200)
        
        # Structure detection regex patterns
        self.patterns = {
            "section_header": r'^[\s]*([\d]+\.[\d\.]*)\s+([A-Z][^\n]+?)(?:\n|$)',
            "table_start": r'(?:^|\n)(\|.+\|.*\n)+\|[\s\-:]+\|',
            "procedure_step": r'^\s*(\d+)\.\s+',
            "warning": r'(?i)^\s*(?:CAUTION|WARNING|DANGER|IMPORTANT)(?::|\b)',
            "note": r'(?i)^\s*(?:NOTE|TIP|HINT)(?::|\b)',
            "code_block": r'^```|^\s{4,}\S',
        }
        
        # Noise patterns to filter
        self.noise_patterns = [
            r'^\d+\s*\|\s*\d+$',         # "23 | 80" page numbers
            r'^A6V\d+',                   # Document codes
            r'\.{5,}',                    # TOC dots
            r'^\s*$',                     # Empty lines
            r'^[A-Z]\d+V\d+_\w+',        # Document headers
        ]
        
        # Protected patterns (always keep)
        self.protected_patterns = [
            r'(?i)warning|caution|danger|important',
            r'(?i)^tip:|^hint:|^note:',
            r'^\d+\.\s+',                # Numbered steps
            r'(?i)default:|required:|optional:',
        ]
    
    def chunk_document(self, text: str) -> List[Dict[str, Any]]:
        """
        Main chunking method using Option A strategy.
        
        Returns list of dicts with:
        - text: chunk content
        - type: 'section', 'procedure', 'table', 'warning', 'normal'
        - size: character count
        """
        
        # Step 1: Identify atomic units (must stay together)
        atomic_units = self._identify_atomic_units(text)
        
        # Step 2: Split at semantic boundaries (respect structure)
        semantic_chunks = self._split_at_semantic_boundaries(text, atomic_units)
        
        # Step 3: Apply soft size limits (merge small, split large at paragraph)
        sized_chunks = self._apply_size_management(semantic_chunks)
        
        # Step 4: Smart filter (content-based, not size-based)
        final_chunks = self._smart_filter(sized_chunks)
        
        return final_chunks
    
    def _identify_atomic_units(self, text: str) -> List[Dict[str, Any]]:
        """
        Identify content that must never be split.
        
        Returns list of atomic units with positions.
        """
        atomic = []
        
        # Find tables (atomic)
        for match in re.finditer(self.patterns["table_start"], text, re.MULTILINE):
            start = match.start()
            # Find table end (next non-pipe line or next header)
            end = text.find('\n\n', start)
            if end == -1:
                end = len(text)
            
            atomic.append({
                "type": "table",
                "start": start,
                "end": end,
                "text": text[start:end]
            })
        
        # Find procedures (all steps together)
        lines = text.split('\n')
        proc_start = None
        proc_lines = []
        
        for i, line in enumerate(lines):
            if re.match(self.patterns["procedure_step"], line):
                if proc_start is None:
                    proc_start = i
                proc_lines.append(i)
            elif proc_start is not None and proc_lines:
                # Procedure ended
                start_pos = sum(len(lines[j]) + 1 for j in range(proc_start))
                end_pos = sum(len(lines[j]) + 1 for j in range(i))
                
                atomic.append({
                    "type": "procedure",
                    "start": start_pos,
                    "end": end_pos,
                    "text": '\n'.join(lines[proc_start:i])
                })
                proc_start = None
                proc_lines = []
        
        # Find warnings/cautions (atomic - must stay with context)
        for match in re.finditer(self.patterns["warning"], text, re.MULTILINE | re.IGNORECASE):
            start = match.start()
            end = text.find('\n', start)
            if end == -1:
                end = len(text)
            
            atomic.append({
                "type": "warning",
                "start": start,
                "end": end,
                "text": text[start:end]
            })
        
        return atomic
    
    def _split_at_semantic_boundaries(
        self, 
        text: str, 
        atomic_units: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Split text at semantic boundaries (section headers, paragraphs).
        Respects atomic units by never splitting them.
        """
        
        chunks = []
        current_pos = 0
        
        # Primary split points: section headers
        section_splits = []
        for match in re.finditer(self.patterns["section_header"], text, re.MULTILINE):
            section_splits.append(match.start())
        
        # If no section headers, use paragraph boundaries
        if not section_splits:
            section_splits = [i for i, c in enumerate(text) if text[i:i+2] == '\n\n']
        
        # Create chunks at split points, respecting atomic units
        split_points = [0] + section_splits + [len(text)]
        split_points = sorted(set(split_points))
        
        for i in range(len(split_points) - 1):
            chunk_start = split_points[i]
            chunk_end = split_points[i + 1]
            chunk_text = text[chunk_start:chunk_end].strip()
            
            if not chunk_text:
                continue
            
            # Check if any atomic unit is in this chunk
            atomic_in_chunk = [au for au in atomic_units 
                              if chunk_start <= au["start"] < chunk_end]
            
            chunks.append({
                "text": chunk_text,
                "start": chunk_start,
                "end": chunk_end,
                "size": len(chunk_text),
                "atomic_units": atomic_in_chunk,
                "type": self._detect_chunk_type(chunk_text)
            })
        
        return chunks
    
    def _apply_size_management(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply soft size limits:
        - Target: 2000 chars
        - Max: 4000 chars
        - Min: NONE (keep all content)
        - Merge small chunks, split large chunks at paragraph boundaries
        """
        
        managed = []
        merged_buffer = ""
        merged_size = 0
        
        for chunk in chunks:
            text = chunk["text"]
            size = chunk["size"]
            
            # RULE 1: If chunk has atomic units, keep it whole
            if chunk.get("atomic_units"):
                if merged_buffer:
                    managed.append({
                        "text": merged_buffer.strip(),
                        "size": merged_size,
                        "type": "merged"
                    })
                    merged_buffer = ""
                    merged_size = 0
                
                managed.append(chunk)
                continue
            
            # RULE 2: If chunk < target, accumulate to merge
            if size < self.target_size:
                merged_buffer += "\n\n" + text if merged_buffer else text
                merged_size += size + 2
                
                # If accumulated size >= target, finalize
                if merged_size >= self.target_size:
                    managed.append({
                        "text": merged_buffer.strip(),
                        "size": merged_size,
                        "type": "merged"
                    })
                    merged_buffer = ""
                    merged_size = 0
                continue
            
            # RULE 3: If chunk > max, split at paragraph boundaries
            if size > self.max_size:
                if merged_buffer:
                    managed.append({
                        "text": merged_buffer.strip(),
                        "size": merged_size,
                        "type": "merged"
                    })
                    merged_buffer = ""
                    merged_size = 0
                
                # Split at paragraph boundaries
                para_splits = self._split_at_paragraphs(text, self.target_size)
                for para_chunk in para_splits:
                    managed.append({
                        "text": para_chunk.strip(),
                        "size": len(para_chunk),
                        "type": "split"
                    })
                continue
            
            # RULE 4: Chunk is in target range, add to managed
            if merged_buffer:
                managed.append({
                    "text": merged_buffer.strip(),
                    "size": merged_size,
                    "type": "merged"
                })
                merged_buffer = ""
                merged_size = 0
            
            managed.append(chunk)
        
        # Don't forget last merged buffer
        if merged_buffer:
            managed.append({
                "text": merged_buffer.strip(),
                "size": merged_size,
                "type": "merged"
            })
        
        return managed
    
    def _split_at_paragraphs(self, text: str, target_size: int) -> List[str]:
        """Split large text at paragraph boundaries (\\n\\n)."""
        paragraphs = text.split('\n\n')
        chunks = []
        current = ""
        
        for para in paragraphs:
            if not current:
                current = para
            elif len(current) + len(para) + 2 < target_size * 1.5:  # Allow 50% over
                current += "\n\n" + para
            else:
                chunks.append(current)
                current = para
        
        if current:
            chunks.append(current)
        
        return chunks
    
    def _smart_filter(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filter chunks based on CONTENT, not SIZE.
        
        Remove: Noise patterns only
        Keep: Everything else (including small important content)
        """
        
        filtered = []
        
        for chunk in chunks:
            text = chunk["text"].strip()
            
            # Skip if empty
            if not text:
                continue
            
            # ALWAYS KEEP if matches protected pattern
            if any(re.search(pattern, text, re.IGNORECASE) 
                   for pattern in self.protected_patterns):
                filtered.append(chunk)
                continue
            
            # REMOVE if matches noise pattern
            if any(re.match(pattern, text, re.IGNORECASE) 
                   for pattern in self.noise_patterns):
                continue
            
            # DEFAULT: KEEP
            filtered.append(chunk)
        
        return filtered
    
    def _detect_chunk_type(self, text: str) -> str:
        """Detect type of chunk based on content."""
        if re.search(self.patterns["table_start"], text, re.MULTILINE):
            return "table"
        elif re.search(self.patterns["procedure_step"], text, re.MULTILINE):
            return "procedure"
        elif re.search(self.patterns["warning"], text, re.IGNORECASE):
            return "warning"
        elif re.search(self.patterns["section_header"], text, re.MULTILINE):
            return "section"
        else:
            return "normal"


# =============================================================================
# PDF PARSER - Unstructured.io Integration
# =============================================================================

class UnstructuredPDFParser:
    """
    PDF parser using Unstructured.io for better structure extraction.
    Extracts text, tables, and image locations.
    """
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.strategy = config.get("ingestion_config.unstructured_strategy", "fast")
    
    def parse_pdf(self, pdf_path: str) -> Tuple[List[Dict], List[Dict]]:
        """
        Parse PDF and return structured elements and images.
        
        Returns:
            Tuple of (elements_list, images_list)
        """
        pdf_path = Path(pdf_path).resolve()
        
        if not UNSTRUCTURED_AVAILABLE:
            logger.warning("Unstructured not available, using fallback parser")
            return self._fallback_parse(pdf_path)
        
        try:
            logger.info(f"[DOC] Parsing with Unstructured.io: {pdf_path.name}")
            
            elements = partition_pdf(
                filename=str(pdf_path),
                strategy=self.strategy,
                include_page_breaks=True,
                extract_images_in_pdf=False,  # We handle images separately
                infer_table_structure=True
            )
            
            # Process elements
            processed_elements = []
            current_page = 1
            current_section = ""
            
            for elem in elements:
                elem_dict = {
                    "type": type(elem).__name__,
                    "text": str(elem),
                    "page": getattr(elem.metadata, 'page_number', current_page) if hasattr(elem, 'metadata') else current_page,
                    "section": current_section
                }
                
                # Track sections from titles
                if isinstance(elem, Title):
                    current_section = str(elem)[:100]
                    elem_dict["is_heading"] = True
                
                # Track page breaks
                if "PageBreak" in type(elem).__name__:
                    current_page += 1
                    continue
                
                if elem_dict["text"].strip():
                    processed_elements.append(elem_dict)
            
            logger.info(f"[OK] Extracted {len(processed_elements)} elements from {pdf_path.name}")
            return processed_elements, []
            
        except Exception as e:
            logger.error(f"Unstructured parsing failed: {e}")
            return self._fallback_parse(pdf_path)
    
    def _fallback_parse(self, pdf_path: Path) -> Tuple[List[Dict], List[Dict]]:
        """Fallback to PyPDF if Unstructured fails."""
        try:
            from langchain_community.document_loaders import PyPDFLoader
            
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            
            elements = []
            for doc in docs:
                elements.append({
                    "type": "NarrativeText",
                    "text": doc.page_content,
                    "page": doc.metadata.get("page", 1) + 1,
                    "section": ""
                })
            
            return elements, []
            
        except Exception as e:
            logger.error(f"Fallback parser also failed: {e}")
            return [], []


# =============================================================================
# VECTOR DATABASE BUILDER v2.0
# =============================================================================

class VectorDBBuilderV2:
    """
    Optimized Vector Database Builder for BM25 + FlashRank Reranking.
    Uses 3-Phase Pipeline:
    1. Structure Extraction (DocumentStructureExtractor) - 100% accurate section/parent
    2. Intelligent Chunking (section-aware, 2000-3000 chars)
    3. Focused LLM Generation (summary, topics, subtopics, tags only)
    """
    
    def __init__(self, config_path: str = None):
        self.config = ConfigManager(config_path)
        self.metadata_generator = ZeroEmptyMetadataGenerator(self.config)
        self.pdf_parser = UnstructuredPDFParser(self.config)
        self.structure_extractor = DocumentStructureExtractor()  # NEW: Structure extractor
        self.semantic_chunker = HybridSemanticChunker(self.config)  # NEW: Hybrid semantic chunking
        self.embeddings = self._init_embeddings()
        
        # Image manager
        vector_db_path = self.config.get("project_settings.vector_db_path", "./vectorDatabase")
        self.image_manager = ImageManager(
            db_path=os.path.join(vector_db_path, "images.db"),
            img_dir=os.path.join(vector_db_path, "images")
        )
        
        # Registries
        self.document_registry: Dict[str, Dict] = {}
        self.chunk_registry: Dict[str, Dict] = {}
        self.chunk_content: Dict[str, str] = {}
        self.bm25_corpus: List[str] = []
        
        # Current document structure (set per-document)
        self.current_structure: Optional[DocumentStructure] = None
        
        # Global progress tracking for multiple documents
        self.global_pbar: Optional[tqdm] = None
        self.total_documents: int = 0
        self.processed_documents: int = 0
        
        # Setup directories
        self._setup_directories()
    
    def _init_embeddings(self) -> OllamaEmbeddings:
        """Initialize embeddings model."""
        return OllamaEmbeddings(
            model=self.config.get("retrieval_config.embeddings_model", "mxbai-embed-large:latest"),
            base_url=self.config.get("llm_config.base_url", "http://172.17.16.39:11434")
        )
    
    def _setup_directories(self):
        """Create necessary directories."""
        vector_db_path = self.config.get("project_settings.vector_db_path", "./vectorDatabase")
        os.makedirs(vector_db_path, exist_ok=True)
        os.makedirs(os.path.join(vector_db_path, "images"), exist_ok=True)
    
    def process_single_document(self, pdf_path: str) -> str:
        """
        Process a single PDF document using 3-Phase Pipeline.
        
        Phase 1: Structure Extraction (100% accurate section/parent)
        Phase 2: Intelligent Chunking (section-aware)
        Phase 3: Focused LLM Generation (summary, topics, tags)
        
        Returns doc_id.
        """
        pdf_path = Path(pdf_path).resolve()
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"File not found: {pdf_path}")
        
        doc_id = self._generate_doc_id(pdf_path)
        file_hash = self._calculate_file_hash(pdf_path)
        
        print(f"\n{'='*70}")
        print(f"[INFO] Processing: {pdf_path.name}")
        print(f"[INFO] Doc ID: {doc_id}")
        print(f"[CONFIG] Pipeline: 3-Phase (Structure → Chunking → LLM)")
        print(f"{'='*70}")
        
        # =================================================================
        # PHASE 1: Structure Extraction (DocumentStructureExtractor)
        # =================================================================
        print("\n[BUILD] PHASE 1: Extracting Document Structure...")
        self.current_structure = self.structure_extractor.extract_structure(str(pdf_path))
        print(f"   [OK] Found {len(self.current_structure.sections)} sections")
        print(f"   [OK] Front matter pages: {list(self.current_structure.front_matter_pages.keys())}")
        print(f"   [OK] First chapter page: {self.current_structure.first_chapter_page}")
        
        # Print section hierarchy preview
        if self.current_structure.sections:
            print(f"    Section Hierarchy Preview:")
            for section in self.current_structure.sections[:5]:
                parent_info = f" ← [{section.parent_full_title}]" if section.parent_full_title else ""
                print(f"      • {section.full_title} (p.{section.page}){parent_info}")
            if len(self.current_structure.sections) > 5:
                print(f"      ... and {len(self.current_structure.sections) - 5} more")
        
        # =================================================================
        # PHASE 2: Parse PDF and Create Chunks
        # =================================================================
        print("\n� PHASE 2: Parsing PDF and Creating Chunks...")
        
        # Step 2a: Parse PDF with Unstructured.io
        elements, _ = self.pdf_parser.parse_pdf(str(pdf_path))
        print(f"   [OK] Parsed {len(elements)} elements")
        
        # Step 2b: Extract images
        print("   [IMG] Extracting images...")
        images = self._extract_images(str(pdf_path), doc_id)
        print(f"   [OK] Extracted {len(images)} images")
        
        # Step 2c: Create section-aware chunks
        chunks = self._create_chunks_with_structure(elements, pdf_path)
        print(f"   [OK] Created {len(chunks)} chunks (section-aware)")
        
        # =================================================================
        # PHASE 3: Generate Metadata with LLM
        # =================================================================
        print("\n[AI] PHASE 3: Generating Metadata (Zero-Empty Policy)...")
        doc_metadata = self._create_document_metadata(pdf_path, doc_id, file_hash, len(chunks))
        chunk_metadatas = self._generate_chunk_metadata_with_structure(chunks, doc_metadata)
        print(f"   [OK] Generated metadata for {len(chunk_metadatas)} chunks")
        
        # =================================================================
        # POST-PROCESSING
        # =================================================================
        
        # Link images to chunks
        print("\n[LINK] Linking images to chunks...")
        self._link_images_to_chunks(images, chunk_metadatas, chunks)
        
        # Save registries
        print("\n[SAVE] Saving registries...")
        self._save_registries(doc_metadata, chunk_metadatas, chunks)
        
        # Build FAISS index
        print("\n[METRIC] Building FAISS index...")
        self._build_faiss_index(chunks, chunk_metadatas)
        
        # Build BM25 corpus
        print("\n Building BM25 corpus...")
        self._build_bm25_corpus(chunk_metadatas)
        
        # Print quality summary
        self._print_quality_summary(chunk_metadatas)
        
        print(f"\n{'='*70}")
        print(f"[OK] Successfully processed: {pdf_path.name}")
        print(f"    Chunks: {len(chunks)}")
        print(f"   [IMG] Images: {len(images)}")
        print(f"    Sections: {len(self.current_structure.sections)}")
        print(f"{'='*70}\n")
        
        return doc_id
    
    def process_all_documents(self, parallel: bool = False):
        """
        Process all documents in the configured directory.
        Uses global progress bar for all documents.
        """
        doc_dir = Path(self.config.get("project_settings.current_directory"))
        
        if not doc_dir.exists():
            raise FileNotFoundError(f"Documents directory not found: {doc_dir}")
        
        pdf_files = list(doc_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"[WARN] No PDF files found in {doc_dir}")
            return
        
        print(f"\n{'='*70}")
        print(f"[DOCS] Found {len(pdf_files)} PDF files to process")
        print(f"{'='*70}\n")
        
        self.total_documents = len(pdf_files)
        
        # Create global progress bar for all documents
        self.global_pbar = tqdm(total=len(pdf_files), desc="[GLOBAL] Processing all documents", unit="doc")
        
        try:
            if parallel:
                self._process_parallel(pdf_files)
            else:
                for pdf_path in pdf_files:
                    try:
                        self.process_single_document(str(pdf_path))
                        self.processed_documents += 1
                        self.global_pbar.update(1)
                    except Exception as e:
                        logger.error(f"Failed to process {pdf_path.name}: {e}")
                        print(f"[FAIL] Error processing {pdf_path.name}: {e}")
                        self.global_pbar.update(1)
            
            # Final save
            self._save_final_index()
            
        finally:
            if self.global_pbar:
                self.global_pbar.close()
        
        print(f"\n{'='*70}")
        print(f"[OK] Processed {self.processed_documents}/{self.total_documents} documents")
        print(f"{'='*70}\n")
    
    def _process_parallel(self, pdf_files: List[Path]):
        """
        Process documents in parallel with intelligent batching.
        
        ARCHITECTURE: Nested Parallelism (2 levels)
        ════════════════════════════════════════════════════════════════════
        
        LEVEL 1: Document Parallelism (Multiple PDFs at once)
        - Configurable document_workers (default 4)
        - Processes 3-6 PDFs simultaneously
        - Each PDF gets its own thread
        
        LEVEL 2: Chunk Parallelism (Within each PDF)
        - Configurable chunk_workers (default 8-12 per PDF)
        - Each chunk processed by dedicated LLM instance
        - All chunks of same PDF run in parallel
        
        Total Concurrent LLM Requests: doc_workers × chunk_workers
        Example: 4 PDFs × 8 workers = 32 concurrent requests
        
        BATCHING STRATEGY:
        - Processes PDFs in batches to manage memory
        - Each batch: N documents processed simultaneously
        - Next batch starts after current batch completes
        - Reduces peak memory usage while maintaining parallelism
        """
        
        # Get configuration for parallelism
        doc_workers = self.config.get("ingestion_config.document_workers", 4)
        chunk_workers = self.config.get("ingestion_config.metadata_max_workers", 8)
        
        # Constrain doc_workers based on system capacity
        total_concurrent = doc_workers * chunk_workers
        max_concurrent = 32  # Conservative limit for Ollama server
        
        if total_concurrent > max_concurrent:
            # Reduce document workers if concurrent requests too high
            doc_workers = max(1, max_concurrent // chunk_workers)
            logger.warning(
                f"[WARN] Total concurrent requests ({total_concurrent}) exceeds limit ({max_concurrent}). "
                f"Reducing document workers to {doc_workers}"
            )
        
        logger.info(f"[INFO] Parallel processing: {doc_workers} doc workers × {chunk_workers} chunk workers = {doc_workers * chunk_workers} concurrent")
        
        # Process in batches
        for batch_start in range(0, len(pdf_files), doc_workers):
            batch_end = min(batch_start + doc_workers, len(pdf_files))
            batch = pdf_files[batch_start:batch_end]
            
            print(f"\n{'='*70}")
            print(f"[BATCH] Processing batch {batch_start // doc_workers + 1}: PDFs {batch_start + 1}-{batch_end} of {len(pdf_files)}")
            print(f"{'='*70}")
            
            # Process batch in parallel
            self._process_batch_parallel(batch)
        
        logger.info(f"[OK] All {len(pdf_files)} documents processed")
    
    def _process_batch_parallel(self, batch: List[Path]):
        """
        Process a batch of PDFs in parallel.
        Each PDF runs in its own thread with its own LLM pool.
        """
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            futures = {
                executor.submit(self.process_single_document, str(pdf)): pdf 
                for pdf in batch
            }
            
            for future in as_completed(futures):
                pdf = futures[future]
                try:
                    future.result()
                    self.processed_documents += 1
                except Exception as e:
                    logger.error(f"Failed to process {pdf.name}: {e}")
                    print(f"[FAIL] Error processing {pdf.name}: {e}")
                finally:
                    self.global_pbar.update(1)
    
    def _generate_doc_id(self, file_path: Path) -> str:
        """Generate consistent document ID."""
        return f"doc_{hashlib.md5(str(file_path).encode()).hexdigest()[:8]}"
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of file."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _extract_images(self, pdf_path: str, doc_id: str) -> List[Dict]:
        """
        Extract actual images from PDF using ImageManager.
        
        Returns list of image dicts with:
        - image_id, name, checksum, caption, content_relation
        """
        try:
            logger.info(f"[IMG] Extracting images from PDF...")
            images = self.image_manager.extract_images_from_pdf(pdf_path, doc_id)
            logger.info(f"[OK] Extracted {len(images)} images")
            return images
            
        except Exception as e:
            logger.warning(f"Image extraction failed: {e}. Continuing without images.")
            return []
    
    def _create_chunks(
        self, 
        elements: List[Dict], 
        pdf_path: Path
    ) -> List[Document]:
        """
        Create chunks from parsed elements.
        - Filters garbage content (TOC dots, page numbers)
        - Enforces minimum chunk size
        - Tracks section hierarchy
        """
        chunk_size = self.config.get("ingestion_config.chunk_size", 1500)
        chunk_overlap = self.config.get("ingestion_config.chunk_overlap", 300)
        min_chunk_size = 100  # Minimum characters for a valid chunk
        
        # First, detect and store the section hierarchy from the document
        self.section_hierarchy = self._build_section_hierarchy(elements)
        
        # Combine elements by page while tracking sections
        page_texts = defaultdict(list)
        page_sections = defaultdict(str)
        
        for elem in elements:
            page = elem.get("page", 1)
            text = elem.get("text", "").strip()
            
            # Filter garbage content
            if not text:
                continue
            
            # Skip garbage patterns
            if self._is_garbage_content(text):
                continue
            
            page_texts[page].append(text)
            
            if elem.get("is_heading"):
                page_sections[page] = text
        
        # Create text splitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks = []
        chunk_index = 0
        current_section_num = ""
        current_section_title = ""
        
        for page in sorted(page_texts.keys()):
            page_text = "\n".join(page_texts[page])
            
            # Clean page text
            page_text = self._clean_page_text(page_text)
            
            if not page_text.strip() or len(page_text.strip()) < min_chunk_size:
                continue
            
            section = page_sections.get(page, "")
            
            # Track section numbers for hierarchy
            section_match = re.match(r'^(\d+(?:\.\d+)*)\s+(.+)', section)
            if section_match:
                current_section_num = section_match.group(1)
                current_section_title = section_match.group(2)
            
            # Split page text
            page_chunks = splitter.split_text(page_text)
            
            for chunk_text in page_chunks:
                # Clean chunk text
                chunk_text = self._clean_chunk_text(chunk_text)
                
                # Enforce minimum chunk size
                if len(chunk_text.strip()) < min_chunk_size:
                    continue
                
                chunk_index += 1
                doc = Document(
                    page_content=chunk_text,
                    metadata={
                        "page": page,
                        "chunk_index": chunk_index,
                        "section": section,
                        "section_num": current_section_num,
                        "section_title": current_section_title,
                        "source": str(pdf_path)
                    }
                )
                chunks.append(doc)
        
        return chunks
    
    def _create_chunks_with_structure(
        self, 
        elements: List[Dict], 
        pdf_path: Path
    ) -> List[Document]:
        """
        Create chunks using HYBRID SEMANTIC + SIZE CHUNKING (Option A).
        
        4-Layer Strategy:
        1. STRUCTURE DETECTION: Identify tables, procedures, warnings
        2. SEMANTIC BOUNDARIES: Split at sections/paragraphs, not char count
        3. SIZE MANAGEMENT: Target 2000, Max 4000, Min: NONE
        4. SMART FILTERING: Keep all meaningful content, remove only noise
        
        Key improvements:
        - Uses HybridSemanticChunker for intelligent splitting
        - Respects tables, procedures, warnings (atomic units)
        - No minimum chunk size filtering (keeps all important content)
        - Soft size targets instead of hard limits
        """
        
        # Combine elements by page
        page_texts = defaultdict(list)
        
        for elem in elements:
            page = elem.get("page", 1)
            text = elem.get("text", "").strip()
            
            # Filter garbage content
            if not text or self._is_garbage_content(text):
                continue
            
            page_texts[page].append(text)
        
        chunks = []
        chunk_index = 0
        
        for page in sorted(page_texts.keys()):
            page_text = "\n".join(page_texts[page])
            
            # Clean page text
            page_text = self._clean_page_text(page_text)
            
            if not page_text.strip():
                continue
            
            # Use HYBRID SEMANTIC CHUNKER (Option A)
            semantic_chunks = self.semantic_chunker.chunk_document(page_text)
            
            for chunk_dict in semantic_chunks:
                chunk_text = chunk_dict["text"]
                chunk_type = chunk_dict["type"]
                
                if not chunk_text.strip():
                    continue
                
                # Get section info from structure extractor
                section_heading, parent_section, is_front_matter, fm_type = \
                    self.structure_extractor.get_section_for_chunk(
                        self.current_structure, chunk_text, page
                    )
                
                chunk_index += 1
                
                # Create document with metadata
                doc = Document(
                    page_content=chunk_text,
                    metadata={
                        "page": page,
                        "chunk_index": chunk_index,
                        "chunk_type": chunk_type,  # NEW: Chunk type from semantic chunker
                        "section_heading": section_heading,
                        "parent_section": parent_section,
                        "is_front_matter": is_front_matter,
                        "front_matter_type": fm_type if is_front_matter else "",
                        "source": str(pdf_path)
                    }
                )
                chunks.append(doc)
        
        return chunks
    
    def _is_garbage_content(self, text: str) -> bool:
        """Check if text is garbage (TOC, page numbers, etc.)"""
        # Normalize text
        text_clean = text.strip()
        
        # Skip empty or very short text
        if len(text_clean) < 10:
            return True
        
        # Skip TOC entries with dots
        if re.search(r'\.{4,}', text_clean):
            return True
        
        # Skip page number only lines (e.g., "A6V11339011_en--_32 23  | 80")
        if re.match(r'^[A-Z]\d+V\d+.*\d+\s*\|\s*\d+$', text_clean):
            return True
        
        # Skip standalone page numbers
        if re.match(r'^\d+\s*\|\s*\d+\s*[A-Z]', text_clean):
            return True
        
        if re.match(r'^[A-Z]\d+V\d+_\w+\s+\d+\s*\|\s*\d+$', text_clean):
            return True
        
        # Skip lines that are just numbers and document codes
        if re.match(r'^[\d\s\|]+$', text_clean):
            return True
        
        return False
    
    def _clean_page_text(self, text: str) -> str:
        """Clean page text by removing garbage patterns."""
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            
            # Skip garbage lines
            if self._is_garbage_content(line):
                continue
            
            # Remove page number footers
            line = re.sub(r'\s*[A-Z]\d+V\d+_\w+_?\d*\s*\d*\s*\|\s*\d+\s*$', '', line)
            line = re.sub(r'\s*\d+\s*\|\s*\d+\s*[A-Z]\d+V\d+.*$', '', line)
            
            # Remove TOC dots 
            line = re.sub(r'\.{4,}\s*\d+$', '', line)
            
            if line.strip():
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _clean_chunk_text(self, text: str) -> str:
        """Clean individual chunk text."""
        # Remove document code footers
        text = re.sub(r'[A-Z]\d+V\d+_\w+_?\d*\s*\d*\s*\|\s*\d+', '', text)
        text = re.sub(r'\d+\s*\|\s*\d+\s*[A-Z]\d+V\d+.*', '', text)
        
        # Remove page number patterns at end of lines
        text = re.sub(r'\n\s*\d+\s*\|\s*\d+\s*\n', '\n', text)
        
        # Remove TOC formatting
        text = re.sub(r'\.{4,}\s*\d+', '', text)
        
        # Clean up multiple newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def _build_section_hierarchy(self, elements: List[Dict]) -> Dict[str, str]:
        """
        Build section hierarchy from document elements.
        Maps section numbers to their parent sections.
        E.g., "5.2.1" -> "5.2 VIService"
        """
        hierarchy = {}
        sections_by_num = {}
        
        for elem in elements:
            text = elem.get("text", "").strip()
            
            # Look for numbered sections like "5.2 VIService" or "3.1.2 Creating Objects"
            match = re.match(r'^(\d+(?:\.\d+)*)\s+(.+)', text)
            if match:
                section_num = match.group(1)
                section_title = match.group(2).strip()
                
                # Store the section
                sections_by_num[section_num] = section_title
                
                # Calculate parent section
                parts = section_num.split('.')
                if len(parts) > 1:
                    parent_num = '.'.join(parts[:-1])
                    parent_title = sections_by_num.get(parent_num, "")
                    if parent_title:
                        hierarchy[section_num] = f"{parent_num} {parent_title}"
                    else:
                        # Get chapter level
                        chapter_num = parts[0]
                        chapter_title = sections_by_num.get(chapter_num, "")
                        if chapter_title:
                            hierarchy[section_num] = f"{chapter_num} {chapter_title}"
        
        self.sections_by_num = sections_by_num
        return hierarchy
    
    def _create_document_metadata(
        self, 
        file_path: Path, 
        doc_id: str, 
        file_hash: str,
        total_chunks: int
    ) -> DocumentMetadata:
        """Create document-level metadata with relative paths."""
        
        # Convert to relative path for portability
        try:
            # Get relative path from project root
            project_root = Path(__file__).resolve().parents[2]  # ProSecGPT_Main folder
            rel_path = file_path.relative_to(project_root)
            rel_path_str = str(rel_path).replace('\\', '/')  # Use forward slashes
        except ValueError:
            # If file is not under project root, use basename
            rel_path_str = file_path.name
        
        # Infer document type from filename
        filename = file_path.name.lower()
        doc_type = "Documentation"
        
        type_keywords = {
            "administrator": "Administrator Guide",
            "operator": "Operator Guide", 
            "commissioning": "Commissioning Guide",
            "installation": "Installation Guide",
            "configuration": "Configuration Guide",
            "integration": "Integration Guide",
            "security": "IT Security Guide",
            "planning": "Planning Guide",
            "release": "Release Notes",
            "sdk": "SDK Reference",
            "api": "API Reference"
        }
        
        for keyword, dtype in type_keywords.items():
            if keyword in filename:
                doc_type = dtype
                break
        
        return DocumentMetadata(
            doc_id=doc_id,
            title=file_path.stem.replace("_", " "),
            rel_path=rel_path_str,
            doc_type=doc_type,
            version=self._extract_version(file_path.stem),
            total_pages=0,
            total_chunks=total_chunks,
            doc_summary="",
            hash=file_hash,
            last_modified=file_path.stat().st_mtime,
            last_processed=time.time(),
            filename=file_path.name,
            file_size=file_path.stat().st_size
        )
    
    def _extract_version(self, filename: str) -> str:
        """Extract version from filename."""
        match = re.search(r'MP(\d+\.\d+)', filename)
        if match:
            return f"MP{match.group(1)}"
        return "1.0"
    
    def _generate_chunk_metadata(
        self, 
        chunks: List[Document], 
        doc_metadata: DocumentMetadata
    ) -> List[ChunkMetadata]:
        """Generate metadata for all chunks with progress bar."""
        
        chunk_metadatas = []
        prev_heading = ""
        
        # Get section hierarchy if available
        section_hierarchy = getattr(self, 'section_hierarchy', {})
        
        for chunk in tqdm(chunks, desc="   Generating metadata"):
            chunk_index = chunk.metadata.get("chunk_index", 0)
            page = chunk.metadata.get("page", 1)
            section_num = chunk.metadata.get("section_num", "")
            
            # Generate metadata using LLM with Zero-Empty Policy
            meta_dict = self.metadata_generator.generate_metadata(
                chunk_text=chunk.page_content,
                doc_title=doc_metadata.title,
                doc_type=doc_metadata.doc_type,
                page_number=page,
                chunk_index=chunk_index,
                prev_heading=prev_heading,
                section_num=section_num,
                section_hierarchy=section_hierarchy
            )
            
            # Track heading for next chunk
            prev_heading = meta_dict.get("section_heading", "")
            
            # Create ChunkMetadata
            chunk_meta = ChunkMetadata(
                chunk_id=f"{doc_metadata.doc_id}_chunk{chunk_index}",
                doc_id=doc_metadata.doc_id,
                faiss_id=chunk_index,
                doc_title=doc_metadata.title,
                doc_type=doc_metadata.doc_type,
                page_number=page,
                rel_path=doc_metadata.rel_path,
                section_heading=meta_dict.get("section_heading", ""),
                summary=meta_dict.get("summary", ""),
                topics=meta_dict.get("topics", []),
                subtopics=meta_dict.get("subtopics", []),
                tags=meta_dict.get("tags", []),
                rich_context=meta_dict.get("rich_context", ""),
                chunk_index=chunk_index,
                total_chunks=len(chunks),
                content_length=len(chunk.page_content),
                images=[],
                created_at=datetime.now().isoformat()
            )
            
            chunk_metadatas.append(chunk_meta)
            
            # Store chunk content
            self.chunk_content[chunk_meta.chunk_id] = chunk.page_content
        
        return chunk_metadatas
    
    def _generate_chunk_metadata_with_structure(
        self, 
        chunks: List[Document], 
        doc_metadata: DocumentMetadata
    ) -> List[ChunkMetadata]:
        """
        Generate metadata for chunks using structure-extracted section info.
        Uses ThreadPoolExecutor for parallel LLM calls (8-16 workers).
        
        Key difference from _generate_chunk_metadata:
        - section_heading and parent_section come from chunk metadata (structure extractor)
        - LLM only generates summary, topics, subtopics, tags
        - Much more accurate section/parent values
        - PARALLEL: 8-16 worker threads for LLM metadata generation
        """
        
        # Prepare all chunks for processing
        chunk_items = []
        max_workers = self.config.get("ingestion_config.metadata_max_workers", 12)  # 8-16 workers
        for idx, chunk in enumerate(chunks):
            chunk_index = chunk.metadata.get("chunk_index", 0)
            page = chunk.metadata.get("page", 1)
            section_heading = chunk.metadata.get("section_heading", "Unknown Section")
            is_front_matter = chunk.metadata.get("is_front_matter", False)
            front_matter_type = chunk.metadata.get("front_matter_type", "")
            
            chunk_items.append({
                'chunk': chunk,
                'chunk_index': chunk_index,
                'page': page,
                'section_heading': section_heading,
                'is_front_matter': is_front_matter,
                'front_matter_type': front_matter_type,
                'worker_id': idx % max_workers  # Assign worker thread (0-11 with modulo wraparound)
            })
        
        # Process chunks in parallel with global progress bar
        chunk_metadatas = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_item = {
                executor.submit(
                    self._generate_single_chunk_metadata,
                    item,
                    doc_metadata,
                    len(chunks)
                ): item for item in chunk_items
            }
            
            # Process as completed with progress bar
            with tqdm(total=len(chunk_items), desc="   Generating metadata (parallel)") as pbar:
                for future in as_completed(future_to_item):
                    try:
                        chunk_meta = future.result()
                        chunk_metadatas.append(chunk_meta)
                        # Store chunk content
                        self.chunk_content[chunk_meta.chunk_id] = future_to_item[future]['chunk'].page_content
                        pbar.update(1)
                    except Exception as e:
                        logger.error(f"[ERROR] Metadata generation failed: {e}")
                        pbar.update(1)
        
        # Sort by chunk_index to maintain order
        chunk_metadatas.sort(key=lambda m: m.chunk_index)
        
        return chunk_metadatas
    
    def _generate_single_chunk_metadata(
        self,
        chunk_item: Dict[str, Any],
        doc_metadata: DocumentMetadata,
        total_chunks: int
    ) -> ChunkMetadata:
        """
        Generate metadata for a single chunk (called from thread pool).
        
        This method runs in parallel worker threads.
        Each thread gets its own LLM instance from the pool via worker_id.
        """
        chunk = chunk_item['chunk']
        chunk_index = chunk_item['chunk_index']
        page = chunk_item['page']
        section_heading = chunk_item['section_heading']
        is_front_matter = chunk_item['is_front_matter']
        front_matter_type = chunk_item['front_matter_type']
        worker_id = chunk_item.get('worker_id', 0)  # Get assigned worker thread ID
        
        # Generate metadata using LLM (only summary, topics, subtopics, tags)
        # Pass worker_id to select dedicated LLM instance from pool
        meta_dict = self.metadata_generator.generate_metadata(
            chunk_text=chunk.page_content,
            doc_title=doc_metadata.title,
            doc_type=doc_metadata.doc_type,
            page_number=page,
            chunk_index=chunk_index,
            section_heading=section_heading,
            is_front_matter=is_front_matter,
            front_matter_type=front_matter_type,
            worker_id=worker_id  # This maps to specific LLM instance in pool
        )
        
        # Create ChunkMetadata with structure-accurate section info
        chunk_meta = ChunkMetadata(
            chunk_id=f"{doc_metadata.doc_id}_chunk{chunk_index}",
            doc_id=doc_metadata.doc_id,
            faiss_id=chunk_index,
            doc_title=doc_metadata.title,
            doc_type=doc_metadata.doc_type,
            page_number=page,
            rel_path=doc_metadata.rel_path,
            section_heading=meta_dict.get("section_heading", section_heading),
            summary=meta_dict.get("summary", ""),
            topics=meta_dict.get("topics", []),
            subtopics=meta_dict.get("subtopics", []),
            tags=meta_dict.get("tags", []),
            rich_context=meta_dict.get("rich_context", ""),
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            content_length=len(chunk.page_content),
            images=[],
            created_at=datetime.now().isoformat()
        )
        
        return chunk_meta
    
    def _print_quality_summary(self, chunk_metadatas: List[ChunkMetadata]):
        """Print quality metrics for the generated metadata."""
        
        if not chunk_metadatas:
            return
        
        print(f"\n[METRIC] METADATA QUALITY SUMMARY:")
        print(f"   {'='*50}")
        
        # Calculate metrics
        total = len(chunk_metadatas)
        
        # Section heading quality
        valid_headings = sum(1 for m in chunk_metadatas if m.section_heading and m.section_heading != "Unknown Section")
        
        # Doc type quality
        valid_doctypes = sum(1 for m in chunk_metadatas if m.doc_type and m.doc_type != "Unknown")
        
        # Summary quality
        valid_summaries = sum(1 for m in chunk_metadatas if m.summary and len(m.summary) >= 50)
        
        # Topics quality
        valid_topics = sum(1 for m in chunk_metadatas if m.topics and len(m.topics) >= 3)
        
        # Tags quality
        valid_tags = sum(1 for m in chunk_metadatas if m.tags and len(m.tags) >= 8)
        
        print(f"   Total Chunks: {total}")
        print(f"   [OK] Valid Section Headings: {valid_headings}/{total} ({100*valid_headings/total:.1f}%)")
        print(f"   [OK] Valid Document Types: {valid_doctypes}/{total} ({100*valid_doctypes/total:.1f}%)")
        print(f"   [OK] Valid Summaries (50+ chars): {valid_summaries}/{total} ({100*valid_summaries/total:.1f}%)")
        print(f"   [OK] Valid Topics (3+): {valid_topics}/{total} ({100*valid_topics/total:.1f}%)")
        print(f"   [OK] Valid Tags (8+): {valid_tags}/{total} ({100*valid_tags/total:.1f}%)")
        
        # Sample chunks with section info
        print(f"\n    Sample Chunk Metadata (first 5):")
        for i, m in enumerate(chunk_metadatas[:5]):
            print(f"      [{i+1}] Page {m.page_number}:")
            print(f"          Section: {m.section_heading[:50] if m.section_heading else '(none)'}...")
            print(f"          Topics:  {m.topics[:3] if m.topics else '(none)'}")
            print(f"          Tags:    {m.tags[:3] if m.tags else '(none)'}")
        
        print(f"   {'='*50}")

    def _link_images_to_chunks(
        self, 
        images: List[Dict], 
        chunk_metadatas: List[ChunkMetadata],
        chunks: List[Document]
    ):
        """
        Link extracted images to chunks by page number.
        
        Also extract and store figure/table text references for better searchability.
        """
        if not images:
            logger.info("   No images to link")
        
        # Group images by page
        images_by_page = defaultdict(list)
        for img in images:
            page = img.get("content_relation", {}).get("page", 1)
            images_by_page[page].append(img)
        
        linked_count = 0
        
        # Link actual images to chunks
        for chunk_meta, chunk in zip(chunk_metadatas, chunks):
            page = chunk_meta.page_number
            chunk_text = chunk.page_content
            
            # Link actual images from this page
            page_images = images_by_page.get(page, [])
            for img in page_images:
                chunk_meta.images.append({
                    "image_id": img.get("image_id", ""),
                    "name": img.get("name", ""),
                    "caption": img.get("caption", ""),
                    "type": "embedded"
                })
                linked_count += 1
            
            # Also extract figure/table text references for searchability
            figure_refs = re.findall(
                r'(?:Fig\.?|Figure)\s+(\d+)[:\s\-]*([^\n]{0,80})?',
                chunk_text,
                re.IGNORECASE
            )
            
            table_refs = re.findall(
                r'(?:Table)\s+(\d+)[:\s\-]*([^\n]{0,80})?',
                chunk_text,
                re.IGNORECASE
            )
            
            # Add text references
            for fig_num, fig_caption in figure_refs:
                caption = fig_caption.strip() if fig_caption else f"Figure {fig_num}"
                chunk_meta.images.append({
                    "number": fig_num,
                    "caption": caption[:80],
                    "type": "reference"
                })
            
            for table_num, table_caption in table_refs:
                caption = table_caption.strip() if table_caption else f"Table {table_num}"
                chunk_meta.images.append({
                    "number": table_num,
                    "caption": caption[:80],
                    "type": "reference"
                })
        
        logger.info(f"   Linked {linked_count} images to chunks")
    
    def _save_registries(
        self, 
        doc_metadata: DocumentMetadata,
        chunk_metadatas: List[ChunkMetadata],
        chunks: List[Document]
    ):
        """Save all registries to JSON files."""
        vector_db_path = self.config.get("project_settings.vector_db_path")
        
        # Update document registry
        self.document_registry[doc_metadata.doc_id] = doc_metadata.to_dict()
        
        # Update chunk registry
        for chunk_meta in chunk_metadatas:
            self.chunk_registry[chunk_meta.chunk_id] = chunk_meta.to_dict()
        
        # Save files
        with open(os.path.join(vector_db_path, "document_registry.json"), 'w', encoding='utf-8') as f:
            json.dump(self.document_registry, f, indent=2, ensure_ascii=False)
        
        with open(os.path.join(vector_db_path, "chunk_registry.json"), 'w', encoding='utf-8') as f:
            json.dump(self.chunk_registry, f, indent=2, ensure_ascii=False)
        
        with open(os.path.join(vector_db_path, "chunk_content.json"), 'w', encoding='utf-8') as f:
            json.dump(self.chunk_content, f, indent=2, ensure_ascii=False)
        
        print(f"   [OK] Saved registries to {vector_db_path}")
    
    def _build_faiss_index(
        self, 
        chunks: List[Document], 
        chunk_metadatas: List[ChunkMetadata]
    ):
        """Build FAISS vector index."""
        vector_db_path = self.config.get("project_settings.vector_db_path")
        
        # Create documents with metadata for FAISS
        docs_for_faiss = []
        for chunk, meta in zip(chunks, chunk_metadatas):
            doc = Document(
                page_content=chunk.page_content,
                metadata={
                    "chunk_id": meta.chunk_id,
                    "doc_id": meta.doc_id,
                    "page": meta.page_number,
                    "section_heading": meta.section_heading,
                    "topics": meta.topics,
                    "tags": meta.tags
                }
            )
            docs_for_faiss.append(doc)
        
        # Build FAISS index
        vector_store = FAISS.from_documents(docs_for_faiss, self.embeddings)
        
        # Save index
        vector_store.save_local(vector_db_path)
        print(f"   [OK] FAISS index saved with {len(docs_for_faiss)} vectors")
    
    def _build_bm25_corpus(self, chunk_metadatas: List[ChunkMetadata]):
        """
        Build BM25 corpus from rich_context fields.
        This is what BM25 searches, NOT the raw text.
        """
        vector_db_path = self.config.get("project_settings.vector_db_path")
        
        # Build corpus from rich_context
        bm25_docs = []
        chunk_ids = []
        
        for meta in chunk_metadatas:
            if meta.rich_context:
                bm25_docs.append(meta.rich_context)
                chunk_ids.append(meta.chunk_id)
                self.bm25_corpus.append(meta.rich_context)
        
        # Tokenize for BM25
        tokenized_corpus = [doc.lower().split() for doc in bm25_docs]
        
        if BM25_AVAILABLE and tokenized_corpus:
            # Create BM25 index
            bm25 = BM25Okapi(tokenized_corpus)
            
            # Save BM25 data
            bm25_data = {
                "corpus": bm25_docs,
                "chunk_ids": chunk_ids,
                "tokenized": tokenized_corpus
            }
            
            with open(os.path.join(vector_db_path, "bm25_corpus.pkl"), 'wb') as f:
                pickle.dump(bm25_data, f)
            
            print(f"   [OK] BM25 corpus saved with {len(bm25_docs)} documents")
        else:
            print("   [WARN] BM25 not available or empty corpus")
    
    def _save_final_index(self):
        """Save final combined index after processing all documents."""
        vector_db_path = self.config.get("project_settings.vector_db_path")
        
        # Rebuild complete FAISS index from all chunk content
        if self.chunk_content:
            docs = []
            for chunk_id, content in self.chunk_content.items():
                meta = self.chunk_registry.get(chunk_id, {})
                doc = Document(
                    page_content=content,
                    metadata={
                        "chunk_id": chunk_id,
                        "doc_id": meta.get("doc_id", ""),
                        "page": meta.get("page_number", 1),
                        "section_heading": meta.get("section_heading", ""),
                        "topics": meta.get("topics", []),
                        "tags": meta.get("tags", [])
                    }
                )
                docs.append(doc)
            
            if docs:
                vector_store = FAISS.from_documents(docs, self.embeddings)
                vector_store.save_local(vector_db_path)
                print(f"\n[OK] Final FAISS index saved: {len(docs)} vectors")
        
        # Rebuild complete BM25 corpus
        if self.chunk_registry:
            bm25_docs = []
            chunk_ids = []
            
            for chunk_id, meta in self.chunk_registry.items():
                rich_context = meta.get("rich_context", "")
                if rich_context:
                    bm25_docs.append(rich_context)
                    chunk_ids.append(chunk_id)
            
            if bm25_docs and BM25_AVAILABLE:
                tokenized = [doc.lower().split() for doc in bm25_docs]
                bm25_data = {
                    "corpus": bm25_docs,
                    "chunk_ids": chunk_ids,
                    "tokenized": tokenized
                }
                
                with open(os.path.join(vector_db_path, "bm25_corpus.pkl"), 'wb') as f:
                    pickle.dump(bm25_data, f)
                
                print(f"[OK] Final BM25 corpus saved: {len(bm25_docs)} documents")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="ProSecGPT Vector Database Builder v2.0")
    parser.add_argument("--config", type=str, default=None, help="Path to config.json")
    parser.add_argument("--single", type=str, default=None, help="Process single PDF file")
    parser.add_argument("--parallel", action="store_true", help="Process in parallel")
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("[RUN] ProSecGPT Vector Database Builder v2.0")
    print("   Optimized for BM25 + FlashRank Reranking")
    print("="*60)
    
    try:
        builder = VectorDBBuilderV2(config_path=args.config)
        
        if args.single:
            # Process single document for testing
            builder.process_single_document(args.single)
        else:
            # Process all documents
            builder.process_all_documents(parallel=args.parallel)
        
        print("\n" + "="*60)
        print(" Vector database build complete!")
        print("="*60 + "\n")
        
    except Exception as e:
        logger.exception(f"Build failed: {e}")
        print(f"\n[FAIL] Build failed: {e}")
        raise


if __name__ == "__main__":
    main()
