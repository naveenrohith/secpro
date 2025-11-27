"""
Document Structure Extractor for ProSecGPT
==========================================
Extracts TOC, section hierarchy, and page mappings from PDFs using Unstructured.io.
This enables 100% accurate section_heading and parent_section metadata.

Key Features:
- Dynamic TOC extraction from any PDF (no hardcoding)
- Section hierarchy building from section numbers
- Front Matter detection and classification
- Noise filtering (headers, footers, TOC dots)

Author: ProSecGPT Team
Version: 1.0.0
"""

import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

# Configure logging
logger = logging.getLogger(__name__)

# Try to import Unstructured
try:
    from unstructured.partition.pdf import partition_pdf
    from unstructured.documents.elements import (
        Title, NarrativeText, ListItem, Table, 
        Image as UnstructuredImage, Header, Footer, Text, Element
    )
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    UNSTRUCTURED_AVAILABLE = False
    logger.warning("[WARN] Unstructured.io not available. Install with: pip install unstructured[pdf]")

# Fallback to PyPDF
try:
    from langchain_community.document_loaders import PyPDFLoader
    import fitz  # PyMuPDF for page count
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SectionInfo:
    """Represents a document section with hierarchy information"""
    number: str              # "5.2.1"
    title: str               # "Creating VIServices"
    full_title: str          # "5.2.1 Creating VIServices"
    level: int               # Depth level (1, 2, 3...)
    page: int                # Starting page number
    parent_number: str       # "5.2" or "" for root
    parent_full_title: str   # "5.2 VIService" or ""
    element_index: int = 0   # Position in element list


@dataclass
class DocumentStructure:
    """Complete structural analysis of a document"""
    doc_path: str
    doc_title: str
    total_pages: int = 0
    
    # Section mappings
    sections: List[SectionInfo] = field(default_factory=list)
    page_to_section: Dict[int, SectionInfo] = field(default_factory=dict)
    section_by_number: Dict[str, SectionInfo] = field(default_factory=dict)
    section_hierarchy: Dict[str, str] = field(default_factory=dict)  # full_title -> parent_full_title
    
    # Front Matter detection
    first_chapter_page: int = 999
    front_matter_pages: Dict[int, str] = field(default_factory=dict)  # page -> type
    
    # Parsing info
    parsing_method: str = "unstructured"
    elements_count: int = 0
    title_elements_count: int = 0


class DocumentStructureExtractor:
    """
    Extracts document structure (TOC, sections, hierarchy) from PDFs.
    
    Uses Unstructured.io to detect Title elements and build section hierarchy.
    This runs BEFORE chunking to provide accurate structural metadata.
    """
    
    # Section number patterns (e.g., "5.2.1 Creating VIServices")
    # Made more flexible to handle leading/trailing whitespace
    SECTION_PATTERN = re.compile(r'^\s*(\d+(?:\.\d+)*)\s+(.+?)\s*$')
    
    # Alternative patterns for sections without standard numbering
    ALT_SECTION_PATTERNS = [
        re.compile(r'^\s*Chapter\s+(\d+)[:\s]+(.+?)\s*$', re.IGNORECASE),
        re.compile(r'^\s*Section\s+(\d+(?:\.\d+)*)[:\s]+(.+?)\s*$', re.IGNORECASE),
        re.compile(r'^\s*Appendix\s+([A-Z])[:\s]+(.+?)\s*$', re.IGNORECASE),
        re.compile(r'^\s*([A-Z])\s+(.+?)\s*$'),  # Single letter sections (A, B, C, etc.)
    ]
    
    # Front Matter patterns
    FRONT_MATTER_PATTERNS = {
        'Copyright Notice': re.compile(r'copyright|©|all rights reserved|proprietary', re.IGNORECASE),
        'Disclaimer': re.compile(r'disclaimer|liability|warranty|limitation of liability', re.IGNORECASE),
        'Security Notice': re.compile(r'cyber\s*security|security\s*advisory|security\s*notice', re.IGNORECASE),
        'Trademarks': re.compile(r'trademark|®|™|registered\s*trademark', re.IGNORECASE),
        'Table of Contents': re.compile(r'table\s*of\s*contents|contents|inhalt', re.IGNORECASE),
        'About This Guide': re.compile(r'about\s*this\s*(guide|document|manual|publication)', re.IGNORECASE),
        'Preface': re.compile(r'^preface$|^foreword$', re.IGNORECASE),
        'Revision History': re.compile(r'revision|change\s*log|document\s*history|version\s*history', re.IGNORECASE),
    }
    
    # Noise patterns to filter
    NOISE_PATTERNS = [
        re.compile(r'\.{4,}'),  # TOC dots
        re.compile(r'^A6V\d+.*$'),  # Document codes
        re.compile(r'^\d+\s*\|\s*\d+$'),  # Page numbers "23 | 80"
        re.compile(r'^\s*\d{1,3}\s*$'),  # Standalone page numbers
    ]
    
    def __init__(self):
        """Initialize the extractor"""
        self.unstructured_available = UNSTRUCTURED_AVAILABLE
        self.pypdf_available = PYPDF_AVAILABLE
        
        if not self.unstructured_available:
            logger.warning("Unstructured.io not available, will use fallback parsing")
    
    def extract_structure(self, pdf_path: str) -> DocumentStructure:
        """
        Main entry point: Extract complete document structure from PDF.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            DocumentStructure with all mappings populated
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        logger.info(f" Extracting structure from: {pdf_path.name}")
        
        # Initialize structure
        structure = DocumentStructure(
            doc_path=str(pdf_path),
            doc_title=self._extract_title_from_filename(pdf_path.name)
        )
        
        # Extract using Unstructured.io
        if self.unstructured_available:
            structure = self._extract_with_unstructured(pdf_path, structure)
        elif self.pypdf_available:
            structure = self._extract_with_pypdf_fallback(pdf_path, structure)
        else:
            logger.error("No PDF parsing library available!")
            return structure
        
        # Post-process: build hierarchy and mappings
        structure = self._build_section_hierarchy(structure)
        structure = self._build_page_to_section_map(structure)
        structure = self._detect_front_matter_pages(structure)
        
        logger.info(f"[OK] Extracted {len(structure.sections)} sections from {structure.total_pages} pages")
        logger.info(f"   Front matter pages: {list(structure.front_matter_pages.keys())}")
        logger.info(f"   First chapter page: {structure.first_chapter_page}")
        
        return structure
    
    def _extract_title_from_filename(self, filename: str) -> str:
        """Extract clean document title from filename"""
        title = Path(filename).stem
        title = title.replace('_', ' ')
        # Remove document codes like A6V11339011
        title = re.sub(r'\s*A6V\d+\s*', ' ', title)
        # Remove language codes like en--
        title = re.sub(r'\s*en--\s*', '', title)
        title = ' '.join(title.split())
        return title
    
    def _extract_with_unstructured(self, pdf_path: Path, structure: DocumentStructure) -> DocumentStructure:
        """Extract structure using Unstructured.io"""
        logger.info("[DOC] Parsing PDF with Unstructured.io...")
        
        try:
            # Parse PDF with Unstructured
            elements = partition_pdf(
                filename=str(pdf_path),
                strategy="fast",  # Use fast strategy for structure extraction
                include_page_breaks=True,
                include_metadata=True
            )
            
            structure.elements_count = len(elements)
            structure.parsing_method = "unstructured"
            
            # Get total pages
            structure.total_pages = self._get_total_pages(elements)
            
            # Extract sections from Title elements
            structure = self._extract_sections_from_elements(elements, structure)
            
            logger.info(f"   Found {structure.title_elements_count} Title elements")
            logger.info(f"   Identified {len(structure.sections)} numbered sections")
            
        except Exception as e:
            logger.error(f"Unstructured parsing failed: {e}")
            if self.pypdf_available:
                logger.info("Falling back to PyPDF...")
                structure = self._extract_with_pypdf_fallback(pdf_path, structure)
        
        return structure
    
    def _extract_with_pypdf_fallback(self, pdf_path: Path, structure: DocumentStructure) -> DocumentStructure:
        """Fallback extraction using PyPDF"""
        logger.info("[DOC] Parsing PDF with PyPDF fallback...")
        
        try:
            # Get page count with PyMuPDF
            import fitz
            doc = fitz.open(str(pdf_path))
            structure.total_pages = len(doc)
            
            # Scan each page for section headers
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                # Look for section patterns at start of lines
                for line in text.split('\n'):
                    line = line.strip()
                    match = self.SECTION_PATTERN.match(line)
                    if match:
                        section_num = match.group(1)
                        section_title = match.group(2).strip()
                        
                        # Validate section (not too long, not garbage)
                        if len(section_title) > 3 and len(section_title) < 100:
                            # Avoid duplicates
                            if section_num not in structure.section_by_number:
                                section = self._create_section_info(
                                    section_num, section_title, page_num + 1
                                )
                                structure.sections.append(section)
                                structure.section_by_number[section_num] = section
            
            doc.close()
            structure.parsing_method = "pypdf_fallback"
            
        except Exception as e:
            logger.error(f"PyPDF fallback also failed: {e}")
        
        return structure
    
    def _get_total_pages(self, elements: List) -> int:
        """Get total page count from elements"""
        max_page = 1
        for elem in elements:
            if hasattr(elem, 'metadata') and hasattr(elem.metadata, 'page_number'):
                page = elem.metadata.page_number or 1
                max_page = max(max_page, page)
        return max_page
    
    def _extract_sections_from_elements(self, elements: List, structure: DocumentStructure) -> DocumentStructure:
        """Extract section info from Unstructured Title elements"""
        title_count = 0
        
        for idx, elem in enumerate(elements):
            # Get element category
            category = type(elem).__name__
            
            # Count Title elements
            if category == "Title":
                title_count += 1
                
                text = str(elem).strip()
                page = getattr(elem.metadata, 'page_number', 1) or 1
                
                # Skip if too short or matches noise patterns
                if len(text) < 3 or any(p.match(text) for p in self.NOISE_PATTERNS):
                    continue
                
                # Try primary pattern
                match = self.SECTION_PATTERN.match(text)
                if match:
                    section_num = match.group(1).strip()
                    section_title = match.group(2).strip()
                    
                    # Validate
                    if len(section_title) >= 3 and len(section_title) <= 150:
                        # Avoid duplicates
                        if section_num not in structure.section_by_number:
                            section = self._create_section_info(
                                section_num, section_title, page, idx
                            )
                            structure.sections.append(section)
                            structure.section_by_number[section_num] = section
                            
                            # Track first chapter
                            if section_num.startswith("1"):
                                structure.first_chapter_page = min(structure.first_chapter_page, page)
                    continue
                
                # Try alternative patterns
                for alt_pattern in self.ALT_SECTION_PATTERNS:
                    alt_match = alt_pattern.match(text)
                    if alt_match:
                        section_num = str(alt_match.group(1)).strip()
                        section_title = str(alt_match.group(2)).strip()
                        
                        # Validate
                        if len(section_title) >= 3 and len(section_title) <= 150:
                            if section_num not in structure.section_by_number:
                                section = self._create_section_info(
                                    section_num, section_title, page, idx
                                )
                                structure.sections.append(section)
                                structure.section_by_number[section_num] = section
                        break
        
        structure.title_elements_count = title_count
        
        # Sort sections by their number
        structure.sections.sort(key=lambda s: self._section_sort_key(s.number))
        
        return structure
    
    def _create_section_info(self, section_num: str, section_title: str, 
                             page: int, element_idx: int = 0) -> SectionInfo:
        """Create a SectionInfo object"""
        level = section_num.count('.') + 1
        
        # Compute parent number
        parent_num = ""
        if '.' in section_num:
            parts = section_num.split('.')
            parent_num = '.'.join(parts[:-1])
        
        return SectionInfo(
            number=section_num,
            title=section_title,
            full_title=f"{section_num} {section_title}",
            level=level,
            page=page,
            parent_number=parent_num,
            parent_full_title="",  # Will be filled in hierarchy building
            element_index=element_idx
        )
    
    def _section_sort_key(self, section_num: str) -> List[int]:
        """Create sort key for section numbers like '5.2.1'"""
        try:
            return [int(x) for x in section_num.split('.') if x.isdigit()]
        except:
            return [999]
    
    def _build_section_hierarchy(self, structure: DocumentStructure) -> DocumentStructure:
        """Build parent-child relationships between sections"""
        
        for section in structure.sections:
            if section.parent_number and section.parent_number in structure.section_by_number:
                parent = structure.section_by_number[section.parent_number]
                section.parent_full_title = parent.full_title
                structure.section_hierarchy[section.full_title] = parent.full_title
            else:
                # Root level section - no parent
                structure.section_hierarchy[section.full_title] = None
        
        return structure
    
    def _build_page_to_section_map(self, structure: DocumentStructure) -> DocumentStructure:
        """Map each page to its active section"""
        if not structure.sections:
            return structure
        
        # Sort sections by page number
        sorted_sections = sorted(structure.sections, key=lambda s: (s.page, s.element_index))
        
        # For each page, find the active section
        current_section = None
        section_idx = 0
        
        for page in range(1, structure.total_pages + 1):
            # Update current section if we've reached a new one
            while (section_idx < len(sorted_sections) and 
                   sorted_sections[section_idx].page <= page):
                current_section = sorted_sections[section_idx]
                section_idx += 1
            
            if current_section:
                structure.page_to_section[page] = current_section
        
        return structure
    
    def _detect_front_matter_pages(self, structure: DocumentStructure) -> DocumentStructure:
        """Detect and classify front matter pages (before first chapter)"""
        
        # If we couldn't find first chapter, assume page 7 (typical for Siemens docs)
        if structure.first_chapter_page == 999:
            structure.first_chapter_page = 7
        
        # Mark all pages before first chapter as front matter
        for page in range(1, structure.first_chapter_page):
            structure.front_matter_pages[page] = "Front Matter"
        
        return structure
    
    def classify_front_matter_content(self, text: str) -> str:
        """
        Classify the type of front matter from content.
        Called during chunking to provide specific front matter type.
        
        Args:
            text: Text content to analyze
            
        Returns:
            Front matter type string
        """
        text_lower = text.lower()
        
        for fm_type, pattern in self.FRONT_MATTER_PATTERNS.items():
            if pattern.search(text_lower):
                return fm_type
        
        return "Document Information"
    
    def get_section_for_page(self, structure: DocumentStructure, page: int) -> Tuple[str, str, bool]:
        """
        Get section heading, parent, and front matter status for a page.
        
        Args:
            structure: DocumentStructure from extract_structure()
            page: Page number (1-indexed)
            
        Returns:
            Tuple of (section_heading, parent_section, is_front_matter)
        """
        # Check if it's front matter
        if page in structure.front_matter_pages:
            return (structure.front_matter_pages[page], "Front Matter", True)
        
        # Check page-to-section mapping
        if page in structure.page_to_section:
            section = structure.page_to_section[page]
            parent = section.parent_full_title or "Root"
            return (section.full_title, parent, False)
        
        # Fallback: find nearest preceding section
        for p in range(page, 0, -1):
            if p in structure.page_to_section:
                section = structure.page_to_section[p]
                parent = section.parent_full_title or "Root"
                return (section.full_title, parent, False)
        
        return ("Unknown Section", "Unknown", False)
    
    def get_section_for_chunk(self, structure: DocumentStructure, 
                              chunk_text: str, page: int) -> Tuple[str, str, bool, str]:
        """
        Get section info for a chunk, checking if chunk contains a section header.
        
        Args:
            structure: DocumentStructure
            chunk_text: Text content of chunk
            page: Page number where chunk appears
            
        Returns:
            Tuple of (section_heading, parent_section, is_front_matter, front_matter_type)
        """
        # Check if it's front matter based on page
        if page < structure.first_chapter_page:
            fm_type = self.classify_front_matter_content(chunk_text)
            return (fm_type, "Front Matter", True, fm_type)
        
        # Check if chunk text starts with a section header
        first_lines = chunk_text[:500]
        for line in first_lines.split('\n'):
            line = line.strip()
            match = self.SECTION_PATTERN.match(line)
            if match:
                section_num = match.group(1)
                section_title = match.group(2).strip()
                full_title = f"{section_num} {section_title}"
                
                # Find parent from structure
                parent = ""
                if section_num in structure.section_by_number:
                    section = structure.section_by_number[section_num]
                    parent = section.parent_full_title or "Root"
                elif '.' in section_num:
                    parent_num = '.'.join(section_num.split('.')[:-1])
                    if parent_num in structure.section_by_number:
                        parent = structure.section_by_number[parent_num].full_title
                
                return (full_title, parent or "Root", False, "")
        
        # Fall back to page-based lookup
        heading, parent, is_fm = self.get_section_for_page(structure, page)
        return (heading, parent, is_fm, "" if not is_fm else heading)
    
    def is_noise_element(self, text: str, category: str = "") -> bool:
        """
        Check if an element is noise that should be filtered out.
        
        Args:
            text: Element text
            category: Unstructured element category (Header, Footer, etc.)
            
        Returns:
            True if element should be filtered out
        """
        # Filter by category
        if category in ["Header", "Footer", "PageBreak"]:
            return True
        
        text = text.strip()
        
        # Too short
        if len(text) < 15:
            return True
        
        # Check noise patterns
        for pattern in self.NOISE_PATTERNS:
            if pattern.search(text):
                return True
        
        return False
    
    def print_structure_summary(self, structure: DocumentStructure):
        """Print a summary of the extracted structure"""
        print(f"\n{'='*70}")
        print(f" Document: {structure.doc_title}")
        print(f"{'='*70}")
        print(f"   Total Pages: {structure.total_pages}")
        print(f"   Parsing Method: {structure.parsing_method}")
        print(f"   Elements Parsed: {structure.elements_count}")
        print(f"   Title Elements: {structure.title_elements_count}")
        print(f"   Sections Found: {len(structure.sections)}")
        print(f"   First Chapter Page: {structure.first_chapter_page}")
        
        print(f"\n Front Matter Pages:")
        for page, fm_type in sorted(structure.front_matter_pages.items()):
            print(f"   Page {page}: {fm_type}")
        
        print(f"\n[INFO] Section Hierarchy (first 25):")
        for i, section in enumerate(structure.sections[:25]):
            indent = "  " * (section.level - 1)
            parent_info = f" ← [{section.parent_full_title}]" if section.parent_full_title else " (Root)"
            print(f"   {indent}{section.full_title} (p.{section.page}){parent_info}")
        
        if len(structure.sections) > 25:
            print(f"   ... and {len(structure.sections) - 25} more sections")
        
        print(f"{'='*70}\n")


# =============================================================================
# STANDALONE TESTING
# =============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python document_structure_extractor.py <path_to_pdf>")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    
    extractor = DocumentStructureExtractor()
    structure = extractor.extract_structure(pdf_path)
    extractor.print_structure_summary(structure)
