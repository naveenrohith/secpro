import os
import fitz  # PyMuPDF
import sqlite3
import hashlib
import uuid
import json
import time
import re
from typing import List, Dict, Any, Optional
from pathlib import Path


class ImageManager:
    """
    Enhanced Image Manager for ProSecGPT v2.0
    
    Features:
    - Image extraction from PDFs with deduplication
    - Caption extraction from surrounding text
    - LLM-based summary generation fallback
    - Intelligent image-to-chunk linking
    """
    
    def __init__(self, db_path: str = "data/images/images.db", img_dir: str = "data/images"):
        # Normalize paths and create folders
        self.db_path = str(Path(db_path).resolve())
        self.img_dir = str(Path(img_dir).resolve())
        os.makedirs(self.img_dir, exist_ok=True)
        # Ensure parent dir for DB exists
        db_parent = Path(self.db_path).parent
        os.makedirs(db_parent, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Initialize SQLite schema with enhanced fields for v2.0."""
        with sqlite3.connect(self.db_path) as conn:
            # Create table if not exists with all columns
            conn.execute("""
            CREATE TABLE IF NOT EXISTS images (
                image_id TEXT PRIMARY KEY,
                name TEXT,
                checksum TEXT,
                image_bytes BLOB,
                content_relation TEXT,
                description TEXT,
                caption TEXT,
                section_heading TEXT,
                created_at TEXT
            )
            """)
            
            # Add missing columns for v2.0 upgrade (for existing databases)
            # Get current columns
            cursor = conn.execute("PRAGMA table_info(images)")
            existing_cols = {row[1] for row in cursor.fetchall()}
            
            # Add caption column if missing
            if 'caption' not in existing_cols:
                try:
                    conn.execute("ALTER TABLE images ADD COLUMN caption TEXT")
                except sqlite3.OperationalError:
                    pass  # Column already exists
            
            # Add section_heading column if missing
            if 'section_heading' not in existing_cols:
                try:
                    conn.execute("ALTER TABLE images ADD COLUMN section_heading TEXT")
                except sqlite3.OperationalError:
                    pass  # Column already exists
                    
            # Indexes for fast lookups
            conn.execute("CREATE INDEX IF NOT EXISTS idx_checksum ON images(checksum)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_content_relation ON images(content_relation)")
            conn.commit()

    def _checksum(self, b: bytes) -> str:
        """Calculate SHA256 checksum for image bytes."""
        return hashlib.sha256(b).hexdigest()

    def extract_images_from_pdf(self, pdf_path: str, doc_id: str) -> List[Dict[str, Any]]:
        """
        Extract images from PDF with enhanced metadata.
        
        Returns list of image dicts with:
        - image_id, name, checksum, bytes, content_relation
        - caption (extracted from surrounding text)
        - description (will be generated later)
        """
        images: List[Dict[str, Any]] = []
        pdf_path_resolved = str(Path(pdf_path).resolve())
        
        try:
            pdf = fitz.open(pdf_path_resolved)
        except Exception as e:
            raise RuntimeError(f"Failed to open PDF {pdf_path_resolved}: {e}")

        for page_index in range(len(pdf)):
            page_no = page_index + 1
            page = pdf[page_index]
            
            # Get page text for caption extraction
            page_text = page.get_text("text")
            
            try:
                page_images = pdf.get_page_images(page_index)
            except Exception:
                page_images = []

            for img_idx, img_meta in enumerate(page_images):
                xref = img_meta[0]
                try:
                    base = pdf.extract_image(xref)
                except Exception:
                    continue
                    
                img_bytes = base.get("image")
                ext = base.get("ext", "png")
                if not img_bytes:
                    continue

                checksum = self._checksum(img_bytes)

                # Check for duplicate
                existing = self._find_image_by_checksum(checksum)
                if existing:
                    image_id = existing["image_id"]
                    self._merge_content_relation(image_id, {"pdf": doc_id, "page": page_no, "chunk_id": None})
                    continue

                image_id = str(uuid.uuid4())
                name = f"{doc_id}_p{page_no}_{img_idx}.{ext}"
                
                # Extract caption from surrounding text
                caption = self._extract_caption(page_text, img_idx, page_no)
                
                content_relation = {"pdf": doc_id, "page": page_no, "chunk_id": None}
                created_at = time.strftime("%Y-%m-%d %H:%M:%S")

                # Save file copy
                file_name = f"{checksum}.{ext}"
                file_path = os.path.join(self.img_dir, file_name)
                try:
                    with open(file_path, "wb") as f:
                        f.write(img_bytes)
                except Exception:
                    pass

                images.append({
                    "image_id": image_id,
                    "name": name,
                    "checksum": checksum,
                    "bytes": img_bytes,
                    "content_relation": content_relation,
                    "caption": caption,
                    "description": "",
                    "created_at": created_at
                })

        try:
            pdf.close()
        except Exception:
            pass

        return images

    def _extract_caption(self, page_text: str, img_index: int, page_no: int) -> str:
        """
        Extract image caption from page text.
        
        Looks for patterns like:
        - "Figure 1: Description"
        - "Fig. 1 - Description"
        - "Table 1: Title"
        """
        caption_patterns = [
            r'Figure\s+(\d+)[:\.\-]?\s*([^\n]{10,100})',
            r'Fig\.\s*(\d+)[:\.\-]?\s*([^\n]{10,100})',
            r'Table\s+(\d+)[:\.\-]?\s*([^\n]{10,100})',
            r'Diagram\s*[:\-]?\s*([^\n]{10,80})',
            r'Screenshot[:\s]+([^\n]{10,80})',
            r'Image\s+(\d+)[:\.\-]?\s*([^\n]{10,80})',
        ]
        
        for pattern in caption_patterns:
            matches = re.findall(pattern, page_text, re.IGNORECASE)
            if matches:
                # Try to find the caption corresponding to this image index
                if len(matches) > img_index:
                    match = matches[img_index]
                    if isinstance(match, tuple):
                        return f"Figure {match[0]}: {match[1].strip()}"
                    return match.strip()
                # Return first match as fallback
                match = matches[0]
                if isinstance(match, tuple):
                    return f"Figure {match[0]}: {match[1].strip()}"
                return match.strip()
        
        return f"Image on page {page_no}"

    def _find_image_by_checksum(self, checksum: str) -> Optional[Dict[str, Any]]:
        """Find existing image by checksum to avoid duplicates."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT image_id, name, checksum, content_relation, description, caption, created_at "
                "FROM images WHERE checksum = ?", 
                (checksum,)
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "image_id": row[0],
                "name": row[1],
                "checksum": row[2],
                "content_relation": json.loads(row[3]) if row[3] else {},
                "description": row[4],
                "caption": row[5] or "",
                "created_at": row[6]
            }

    def save_images(self, images: List[Dict[str, Any]]):
        """Insert new images into SQLite with enhanced fields."""
        if not images:
            return
        with sqlite3.connect(self.db_path) as conn:
            for img in images:
                try:
                    conn.execute(
                        """INSERT INTO images 
                           (image_id, name, checksum, image_bytes, content_relation, description, caption, created_at) 
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            img["image_id"], 
                            img["name"], 
                            img["checksum"], 
                            sqlite3.Binary(img["bytes"]),
                            json.dumps(img["content_relation"]), 
                            img.get("description", ""), 
                            img.get("caption", ""),
                            img.get("created_at", "")
                        ),
                    )
                except sqlite3.IntegrityError:
                    continue
            conn.commit()

    def _merge_content_relation(self, image_id: str, new_relation: Dict[str, Any]):
        """Merge a new content_relation entry into existing image record."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT content_relation FROM images WHERE image_id = ?", (image_id,))
            row = cur.fetchone()
            if row:
                try:
                    prev = json.loads(row[0]) if row[0] else {}
                except Exception:
                    prev = {}
                relations = prev if isinstance(prev, list) else [prev] if prev else []
                if new_relation not in relations:
                    relations.append(new_relation)
                conn.execute(
                    "UPDATE images SET content_relation = ? WHERE image_id = ?", 
                    (json.dumps(relations), image_id)
                )
                conn.commit()

    def link_image_to_chunk(self, image_id: str, chunk_id: str):
        """
        Link an image to a specific chunk.
        Updates content_relation to include the chunk_id.
        """
        if not image_id or not chunk_id:
            return
            
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT content_relation FROM images WHERE image_id = ?", (image_id,))
            row = cur.fetchone()
            prev_list = []
            
            if row and row[0]:
                try:
                    prev_json = json.loads(row[0])
                except Exception:
                    prev_json = []
                prev_list = prev_json if isinstance(prev_json, list) else ([prev_json] if prev_json else [])

            updated = False
            for r in prev_list:
                if isinstance(r, dict) and r.get("chunk_id") in (None, "", []):
                    r["chunk_id"] = chunk_id
                    updated = True
                    
            if not updated:
                prev_list.append({"chunk_id": chunk_id})
                
            conn.execute(
                "UPDATE images SET content_relation = ? WHERE image_id = ?", 
                (json.dumps(prev_list), image_id)
            )
            conn.commit()

    def update_image_summary(self, image_id: str, summary: str, section_heading: str = ""):
        """
        Update image with generated summary and section context.
        Called after LLM generates description.
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE images SET description = ?, section_heading = ? WHERE image_id = ?",
                (summary, section_heading, image_id)
            )
            conn.commit()

    def get_images_by_page(self, doc_id: str, page_number: int) -> List[Dict[str, Any]]:
        """Get all images for a specific page of a document."""
        search_pattern = f'%"pdf": "{doc_id}"%"page": {page_number}%'
        
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """SELECT image_id, name, description, caption, content_relation 
                   FROM images WHERE content_relation LIKE ?""",
                (search_pattern,)
            )
            rows = cur.fetchall()
            
            return [
                {
                    "image_id": r[0],
                    "name": r[1],
                    "description": r[2] or "",
                    "caption": r[3] or "",
                    "content_relation": json.loads(r[4]) if r[4] else {}
                }
                for r in rows
            ]

    def get_images_by_chunk(self, chunk_id: str) -> List[Dict[str, Any]]:
        """Return image rows linked to chunk_id."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """SELECT image_id, name, image_bytes, description, caption 
                   FROM images WHERE content_relation LIKE ?""", 
                (f'%{chunk_id}%',)
            )
            rows = cur.fetchall()
            return [
                {
                    "image_id": r[0],
                    "name": r[1],
                    "image_bytes": r[2],
                    "description": r[3] or "",
                    "caption": r[4] or ""
                }
                for r in rows
            ]

    def get_image_by_id(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Fetch single image by image_id."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """SELECT image_id, name, image_bytes, description, caption, content_relation 
                   FROM images WHERE image_id = ?""", 
                (image_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "image_id": row[0], 
                "name": row[1], 
                "image_bytes": row[2], 
                "description": row[3] or "",
                "caption": row[4] or "",
                "content_relation": json.loads(row[5]) if row[5] else {}
            }

    def get_image_metadata_for_context(self, chunk_id: str) -> List[Dict[str, str]]:
        """
        Get image metadata formatted for LLM context injection.
        Returns lightweight dict without bytes.
        """
        images = self.get_images_by_chunk(chunk_id)
        return [
            {
                "image_id": img["image_id"],
                "name": img["name"],
                "summary": img.get("caption") or img.get("description") or "Image associated with this section"
            }
            for img in images
        ]

    def clear_database(self):
        """Clear all images from database. Use with caution."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM images")
            conn.commit()
        
        # Also clear image files
        for file in Path(self.img_dir).glob("*"):
            try:
                file.unlink()
            except:
                pass
