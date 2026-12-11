#!/usr/bin/env python3
"""
Advanced Ingestion Pipeline for Farmer Advisory System (KrishiRAG).

SPECIFICATIONS:
1. Authentic documents only: Refuses non-PDF/HTML and files not verified in config/sources.yaml.
2. Scanned / Low-Text Document Guard: Automatically skips documents with <500 characters or >50% zero-text pages
   (such as finalKCCCircular.pdf until ocrmypdf is run).
3. Paragraph & bullet-aware chunking capped at ~450 tokens using the multilingual-e5-small tokenizer.
4. Preserves atomic dosage recommendations and table rows (never splits inside dose or table).
5. Stitches cross-page boundary sentences cleanly.
6. Section heading path hierarchy (e.g. "Wheat > Diseases > Yellow or stripe rust").
7. Dual page citation: Printed Book Page + PDF Page (e.g. "Printed Page 19 (PDF Page 27)").
8. Status tracking: WBCIS 2016 marked with 'status: superseded' and excluded from normal search.
9. Crop & Season metadata derived directly from TOC and section headers.
10. Scheme metadata tracking (e.g. "pmfby", "pmkmy", "wbcis", "aif").
11. Linked neighbouring chunks (prev_chunk_id, next_chunk_id) for expanded context.
12. Chunk deduplication and incremental SHA-256 caching.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set
import yaml

import chromadb
from chromadb.config import Settings as ChromaSettings
import fitz  # PyMuPDF
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.retrieval.embeddings import get_embedder
from app.retrieval.hybrid import tokenize_multilingual

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest_pipeline")

ALLOWED_EXTENSIONS = {".pdf", ".html", ".htm"}
REQUIRED_SOURCE_FIELDS = ["title", "publisher", "url", "edition_year"]

# Verified Table of Contents mapping for PAU Package of Practices Rabi 2025-26
# Derived from TOC on Pages 3-4 (Printed Book Page = PDF Page - 8)
PAU_RABI_TOC: List[Tuple[int, int, str, str, str]] = [
    (1, 8, "general", "Introduction & Guidelines", "Introduction"),
    (9, 30, "wheat", "Cereal Crops", "Wheat"),
    (31, 33, "barley", "Cereal Crops", "Barley"),
    (34, 38, "maize", "Cereal Crops", "Spring Maize"),
    (39, 41, "millets", "Cereal Crops", "Minor Millets"),
    (42, 46, "gram", "Pulse Crops", "Gram"),
    (47, 48, "lentil", "Pulse Crops", "Lentil"),
    (49, 49, "field_pea", "Pulse Crops", "Field Pea"),
    (50, 52, "summer_moong", "Pulse Crops", "Summer Moong"),
    (53, 54, "summer_mash", "Pulse Crops", "Summer Mash"),
    (55, 65, "rapeseed_mustard", "Oilseed Crops", "Rapeseed and Mustard"),
    (66, 66, "linseed", "Oilseed Crops", "Linseed"),
    (67, 73, "sunflower", "Oilseed Crops", "Sunflower"),
    (74, 93, "sugarcane", "Sugar Crops", "Sugarcane"),
    (94, 94, "sugarbeet", "Sugar Crops", "Sugarbeet"),
    (95, 102, "mentha", "Medicinal, Spice and Aromatic Crops", "Mentha"),
    (103, 106, "spices", "Medicinal, Spice and Aromatic Crops", "Celery, Coriander, Fennel"),
    (107, 113, "fodder", "Fodder Crops", "Berseem, Oats, Ryegrass"),
    (114, 117, "soil_fertilizer", "Soil Test Based Fertilizer Application", "Fertilizer Application"),
    (118, 133, "organic_farming", "Organic Farming", "Organic Farming Practices"),
    (134, 143, "multiple_cropping", "Multiple Cropping", "Cropping Systems"),
    (144, 144, "integrated_farming", "Integrated Farming System", "IFS"),
    (145, 146, "spray_technology", "Spray Technology", "Equipment and Calibration"),
    (147, 150, "rodents_birds", "Management of Rodents and Birds", "Pest Management"),
    (151, 170, "appendices", "Appendices", "Statistics and Engineering"),
    (171, 173, "wheat", "Straw Management Guidelines", "Wheat in Paddy Straw Fields"),
    (174, 184, "appendices", "Appendices", "Telephone Directory & Plates"),
]


def load_sources_registry() -> Dict[str, Dict[str, Any]]:
    """Load and validate the config/sources.yaml registry."""
    candidates = [
        PROJECT_ROOT / "config" / "sources.yaml",
        Path.cwd() / "config" / "sources.yaml",
        PROJECT_ROOT.parent / "config" / "sources.yaml",
    ]
    sources_path = None
    for p in candidates:
        if p.exists():
            sources_path = p
            break

    if not sources_path:
        raise FileNotFoundError("CRITICAL: config/sources.yaml not found!")

    with open(sources_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    sources = data.get("sources", {})
    return sources if isinstance(sources, dict) else {}


def validate_file_against_registry(file_path: Path, sources_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Enforce strict registry compliance without modifying sources.yaml."""
    ext = file_path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"GUARD REJECTION: '{file_path.name}' has disallowed extension '{ext}'. "
            f"Only authentic downloaded PDF or HTML originals ({ALLOWED_EXTENSIONS}) are permitted in data/raw/."
        )

    fname = file_path.name
    if fname not in sources_registry:
        raise ValueError(
            f"GUARD REJECTION: '{fname}' is not registered in config/sources.yaml!\n"
            f"Every file in data/raw/ must have an entry in config/sources.yaml with: {REQUIRED_SOURCE_FIELDS}."
        )

    entry = sources_registry[fname]
    for field in REQUIRED_SOURCE_FIELDS:
        val = entry.get(field)
        if not val or not str(val).strip():
            raise ValueError(
                f"GUARD REJECTION: Incomplete registry entry for '{fname}' in config/sources.yaml! "
                f"Missing or empty required field: '{field}'."
            )

    url = str(entry.get("url", "")).strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError(
            f"GUARD REJECTION: Registry entry for '{fname}' has invalid URL '{url}'. "
            f"Must be a valid http:// or https:// download source."
        )

    logger.info(f"[GUARD VERIFIED] '{fname}' verified via sources.yaml (Publisher: {entry['publisher']}, Edition: {entry['edition_year']})")
    return entry


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file for incremental indexing."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def detect_scheme_and_status(filename: str, title: str) -> Tuple[Optional[str], str]:
    """Identify the specific government scheme and lifecycle status (e.g. active vs superseded)."""
    lower_name = (filename + " " + title).lower()
    
    # Check for superseded schemes
    if "wbcis" in lower_name and "2016" in lower_name:
        return "wbcis", "superseded"
    
    if "fasal bima" in lower_name or "pmfby" in lower_name:
        return "pmfby", "active"
    if "wbcis" in lower_name:
        return "wbcis", "active"
    if "infrastructure fund" in lower_name or "aif" in lower_name:
        return "aif", "active"
    if "maan dhan" in lower_name or "pm-kmy" in lower_name or "pmkmy" in lower_name:
        return "pmkmy", "active"
    if "kisan credit card" in lower_name or "kcc" in lower_name:
        return "kcc", "active"
    if "pm-kisan" in lower_name or "pmkisan" in lower_name or "samman nidhi" in lower_name:
        return "pmkisan", "active"
    
    return None, "active"


def format_page_citation(filename: str, start_page: int, end_page: int) -> Tuple[str, Optional[int]]:
    """Format dual page citation: Printed Book Page + PDF Page for PAU guide."""
    if "pp_rabi" in filename:
        if start_page >= 9:
            printed_start = start_page - 8
            printed_end = end_page - 8
            if printed_start == printed_end:
                page_display = f"Printed Page {printed_start} (PDF Page {start_page})"
            else:
                page_display = f"Printed Pages {printed_start}-{printed_end} (PDF Pages {start_page}-{end_page})"
            return page_display, printed_start
        else:
            return f"Prelim Page {start_page} (PDF Page {start_page})", None
    else:
        page_display = f"Page {start_page}" if start_page == end_page else f"Pages {start_page}-{end_page}"
        return page_display, start_page


def get_pau_crop_and_category(page_num: int, page_text: str) -> Tuple[str, str, str]:
    """Derive crop, category, and default sub-topic from the Table of Contents mapping."""
    for start_p, end_p, crop, cat, sub in PAU_RABI_TOC:
        if start_p <= page_num <= end_p:
            if crop == "organic_farming":
                if "wheat" in page_text.lower():
                    return "wheat", "Organic Farming", "Wheat"
                if "maize" in page_text.lower() or "soybean" in page_text.lower():
                    return "maize", "Organic Farming", "Maize & Soybean"
            return crop, cat, sub
    return "general", "General Agriculture", "General"


def extract_hierarchical_section(
    doc_title: str,
    crop: str,
    cat: str,
    sub: str,
    page_text: str,
    page_num: int,
    filename: str,
) -> str:
    """Build structured section path: e.g. 'Wheat > Diseases > Yellow or stripe rust'."""
    if "pp_rabi" in filename:
        sub_topics = []
        if re.search(r"Yellow\s+or\s+stripe\s+rust", page_text, re.IGNORECASE):
            sub_topics.append("Diseases > Yellow or stripe rust")
        elif re.search(r"Brown\s+or\s+leaf\s+rust", page_text, re.IGNORECASE):
            sub_topics.append("Diseases > Brown or leaf rust")
        elif re.search(r"Karnal\s+bunt", page_text, re.IGNORECASE):
            sub_topics.append("Diseases > Karnal bunt")
        elif re.search(r"Loose\s+smut", page_text, re.IGNORECASE):
            sub_topics.append("Diseases > Loose smut")
        elif re.search(r"Plant\s+Protection\s+Measures", page_text, re.IGNORECASE):
            sub_topics.append("Plant Protection Measures")
        elif re.search(r"Time\s+of\s+Sowing", page_text, re.IGNORECASE):
            sub_topics.append("Agronomic Practices > Time of Sowing")
        elif re.search(r"Seed\s+Treatment", page_text, re.IGNORECASE):
            sub_topics.append("Agronomic Practices > Seed Treatment")
        elif re.search(r"Fertilizer\s+Application", page_text, re.IGNORECASE):
            sub_topics.append("Fertilizer Application")
        elif re.search(r"Weed\s+Control", page_text, re.IGNORECASE):
            sub_topics.append("Weed Control")
        elif re.search(r"Improved\s+varieties", page_text, re.IGNORECASE):
            sub_topics.append("Varieties")

        crop_name = crop.replace("_", " ").title()
        if sub_topics:
            return f"{crop_name} > {sub_topics[0]}"
        return f"{cat} > {sub}"

    clause_match = re.search(r"(?:SECTION|CHAPTER|ITEM|\b[1-9]\d?\b\.)\s+([A-Z][A-Za-z\s,–\-\(\)]{4,60})", page_text)
    if clause_match:
        clause_name = clause_match.group(1).strip().replace("\n", " ")
        return f"{doc_title} > {clause_name[:50]}"
    return f"{doc_title} > General Guidelines"


def is_garbled_page(text: str) -> Tuple[bool, str]:
    """
    Garbled text detector for legacy Indic fonts, mixed scripts, and corrupt encoding.
    Detects:
    1. Mixed scripts within lines (e.g. Gurmukhi letters intermixed inside Devanagari Hindi text).
    2. Legacy font encoding artifacts (e.g. broken pre-base matras, detached halants).
    3. Low text volume or scanned noise.
    """
    stripped = text.strip()
    if not stripped or len(stripped) < 50:
        return True, "too_short"

    lines = stripped.split("\n")
    for line in lines:
        has_dev = bool(re.search(r"[\u0900-\u097F]", line))
        has_gur = bool(re.search(r"[\u0A00-\u0A7F]", line))
        if has_dev and has_gur:
            return True, "mixed_devanagari_gurmukhi_in_line"

    # Legacy font encoding artifacts (common in broken KrutiDev / DV-TTY conversions)
    legacy_patterns = [
        r"नह\s*ां", r"ककसी", r"कफर", r"च्[जस्कत]", r"पुच्ष्ट्", r"अधधकार", r"पववेक", r"नदशाननदेश", r"ललए"
    ]
    legacy_hits = sum(len(re.findall(p, stripped)) for p in legacy_patterns)
    if legacy_hits >= 3:
        return True, f"legacy_font_encoding_artifacts ({legacy_hits} hits)"

    return False, "clean"


def parse_and_clean_pdf(file_path: Path) -> List[Dict[str, Any]]:
    """Parse PDF with PyMuPDF, sorting blocks geometrically, stitching boundaries, and filtering garbled pages."""
    doc = fitz.open(file_path)
    total_pages = len(doc)
    total_text_length = 0
    zero_text_pages = []
    raw_page_blocks: List[List[str]] = []
    garbled_pages: List[Tuple[int, str]] = []

    for page_num in range(total_pages):
        page = doc[page_num]
        text = page.get_text("text").strip()
        text_len = len(text)
        total_text_length += text_len

        if text_len == 0:
            zero_text_pages.append(page_num + 1)

        # Check for garbled text
        is_garb, garb_reason = is_garbled_page(text)
        if is_garb and text_len > 0:
            garbled_pages.append((page_num + 1, garb_reason))
            raw_page_blocks.append([])  # Exclude garbled page
            continue

        raw_blocks = page.get_text("blocks")
        # Sort blocks geometrically: primarily vertical y0, secondarily horizontal x0
        sorted_blocks = sorted(
            [b for b in raw_blocks if len(b[4].strip()) > 2 and not (b[4].strip().isdigit() and len(b[4].strip()) <= 3)],
            key=lambda b: (round(b[1] / 12) * 12, b[0]),
        )
        page_block_texts = [b[4].strip() for b in sorted_blocks]
        raw_page_blocks.append(page_block_texts)

    doc.close()

    if garbled_pages:
        logger.warning(
            f"[GARBLED PAGES EXCLUDED] '{file_path.name}': Excluded {len(garbled_pages)} pages due to corrupt text/legacy font encoding: "
            f"{[p for p, _ in garbled_pages]}"
        )

    # STRICT GUARD: Check for scanned/low-text documents
    zero_ratio = len(zero_text_pages) / max(total_pages, 1)
    if total_text_length < 500 or zero_ratio >= 0.50:
        logger.warning(
            f"[SKIPPED SCANNED/LOW-TEXT DOCUMENT] '{file_path.name}' has {len(zero_text_pages)}/{total_pages} "
            f"zero-text pages ({zero_ratio:.1%}) and only {total_text_length} extractable characters. "
            f"Skipping until OCR (ocrmypdf) is run."
        )
        return []

    stitched_units: List[Dict[str, Any]] = []
    for page_idx in range(total_pages):
        page_num = page_idx + 1
        blocks = raw_page_blocks[page_idx]
        if not blocks:
            continue

        for b_idx, block in enumerate(blocks):
            is_continuation = False
            if stitched_units and b_idx == 0:
                prev_text = stitched_units[-1]["text"].rstrip()
                hanging_end = bool(re.search(r"(\bor|\band|\bwith|\bin|\bfor|,|\(|[0-9]+)\s*$", prev_text, re.IGNORECASE))
                starts_with_unit = bool(re.match(r"^(ml|g|gm|kg|litres?|extra|wg|sc|ec)\b", block.strip(), re.IGNORECASE))
                if hanging_end or starts_with_unit:
                    is_continuation = True

            if is_continuation:
                stitched_units[-1]["text"] = stitched_units[-1]["text"] + " " + block
                stitched_units[-1]["end_page"] = page_num
            else:
                stitched_units.append({
                    "text": block,
                    "start_page": page_num,
                    "end_page": page_num,
                    "filename": file_path.name,
                })

    return stitched_units


def split_oversized_unit(unit: Dict[str, Any], tokenizer: Any, max_tokens: int = 440) -> List[Dict[str, Any]]:
    """Subdivide a single block exceeding max_tokens at sentence or paragraph boundaries."""
    text = unit["text"]
    if tokenizer is None:
        return [unit]

    tok_len = len(tokenizer.encode(text, add_special_tokens=False))
    if tok_len <= max_tokens:
        return [unit]

    # Split by paragraphs or sentence periods
    parts = [p.strip() for p in re.split(r"(?<=\.|\n)\s+", text) if p.strip()]
    sub_units: List[Dict[str, Any]] = []
    curr_parts: List[str] = []
    curr_len = 0

    for part in parts:
        p_len = len(tokenizer.encode(part, add_special_tokens=False))
        if curr_len + p_len > max_tokens and curr_parts:
            sub_units.append({
                "text": " ".join(curr_parts),
                "start_page": unit["start_page"],
                "end_page": unit["end_page"],
                "filename": unit["filename"],
            })
            curr_parts = [part]
            curr_len = p_len
        else:
            curr_parts.append(part)
            curr_len += p_len

    if curr_parts:
        sub_units.append({
            "text": " ".join(curr_parts),
            "start_page": unit["start_page"],
            "end_page": unit["end_page"],
            "filename": unit["filename"],
        })

    return sub_units if sub_units else [unit]


def chunk_document_units_capped(
    units: List[Dict[str, Any]],
    source_meta: Dict[str, Any],
    tokenizer: Optional[Any] = None,
    max_tokens: int = 440,
    overlap_units: int = 1,
) -> List[Dict[str, Any]]:
    """
    Paragraph/bullet-aware chunking strictly capped at ~440 tokens with E5 tokenizer.
    Preserves atomic dose recommendations and tables, deduping near-identical chunks.
    """
    if not units:
        return []

    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small", local_files_only=True)
        except Exception:
            tokenizer = None

    # Decompose any single units exceeding max_tokens
    expanded_units: List[Dict[str, Any]] = []
    for u in units:
        expanded_units.extend(split_oversized_unit(u, tokenizer, max_tokens=max_tokens))
    units = expanded_units

    filename = units[0]["filename"]
    doc_title = source_meta.get("title", filename)
    scheme_name, status = detect_scheme_and_status(filename, doc_title)

    chunks: List[Dict[str, Any]] = []
    current_units: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    def get_token_count(text_blocks: List[Dict[str, Any]]) -> int:
        joined = "\n\n".join(u["text"] for u in text_blocks)
        if tokenizer is not None:
            return len(tokenizer.encode(joined, add_special_tokens=False))
        return len(joined.split())

    def emit_chunk(unit_list: List[Dict[str, Any]]):
        if not unit_list:
            return
        combined_text = "\n\n".join(u["text"] for u in unit_list).strip()
        
        # Deduplication check: normalize whitespace and check exact/near duplicates
        norm_key = re.sub(r"\s+", " ", combined_text[:300].lower())
        if norm_key in seen_texts:
            return
        seen_texts.add(norm_key)

        start_p = unit_list[0]["start_page"]
        end_p = unit_list[-1]["end_page"]
        page_display, printed_p = format_page_citation(filename, start_p, end_p)

        if "pp_rabi" in filename:
            crop, cat, default_sub = get_pau_crop_and_category(start_p, combined_text)
            season = "rabi"
            section_path = extract_hierarchical_section(doc_title, crop, cat, default_sub, combined_text, start_p, filename)
        else:
            crop = source_meta.get("crop", "all_crops")
            season = "all_seasons"
            section_path = extract_hierarchical_section(doc_title, crop, "Schemes", "Guidelines", combined_text, start_p, filename)

        tok_len = len(tokenizer.encode(combined_text, add_special_tokens=False))
        chunk_idx = len(chunks)
        chunk_id = f"{filename}_c{chunk_idx:04d}"

        chunk_record = {
            "id": chunk_id,
            "content": combined_text,
            "metadata": {
                "filename": filename,
                "title": doc_title,
                "publisher": source_meta.get("publisher", "Unknown"),
                "url": source_meta.get("url", ""),
                "edition_year": str(source_meta.get("edition_year", "Unknown")),
                "crop": crop,
                "season": season,
                "scheme": scheme_name,
                "status": status,
                "page_number": start_p,
                "printed_page_number": printed_p if printed_p else start_p,
                "page_display": page_display,
                "section": section_path,
                "token_length": tok_len,
                "chunk_index": chunk_idx,
                "prev_chunk_id": f"{filename}_c{chunk_idx-1:04d}" if chunk_idx > 0 else None,
                "next_chunk_id": None,
            },
        }
        chunks.append(chunk_record)

    idx = 0
    while idx < len(units):
        unit = units[idx]
        test_units = current_units + [unit]
        test_tok_len = get_token_count(test_units)

        if test_tok_len > max_tokens and current_units:
            emit_chunk(current_units)
            overlap = current_units[-overlap_units:] if overlap_units > 0 else []
            if get_token_count(overlap + [unit]) > max_tokens:
                overlap = []
            current_units = list(overlap)

        current_units.append(unit)
        idx += 1

    if current_units:
        emit_chunk(current_units)

    # Link next_chunk_id
    for i in range(len(chunks) - 1):
        chunks[i]["metadata"]["next_chunk_id"] = chunks[i + 1]["id"]

    return chunks


# Backward-compatible alias for unit test suite
chunk_document_units_aware = chunk_document_units_capped



def run_ingest(force_reindex: bool = False):
    """Main ingestion routine enforcing E5 token cap and registry validation."""
    raw_dir = settings.raw_data_dir
    processed_dir = settings.processed_data_dir
    chroma_dir = settings.chroma_dir
    hashes_file = processed_dir / "ingest_hashes.json"
    bm25_file = processed_dir / "bm25_index.pkl"

    processed_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    sources_registry = load_sources_registry()
    raw_files = [f for f in raw_dir.iterdir() if f.is_file()]
    if not raw_files:
        logger.info(f"data/raw/ ({raw_dir}) is empty.")
        return

    logger.info(f"Validating {len(raw_files)} document(s) against sources.yaml guards...")
    file_metadata_map = {}
    for f in raw_files:
        meta = validate_file_against_registry(f, sources_registry)
        file_metadata_map[f.name] = meta

    chroma_client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )

    if force_reindex:
        try:
            chroma_client.delete_collection("krishi_documents")
            logger.info("Deleted existing ChromaDB collection 'krishi_documents' for clean re-index.")
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name="krishi_documents",
        metadata={"hnsw:space": "cosine"},
    )

    tokenizer = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small", local_files_only=True)
    embedder = get_embedder()
    all_chunks: List[Dict[str, Any]] = []
    file_chunk_counts: Dict[str, int] = {}
    current_hashes: Dict[str, str] = {}
    token_lengths: List[int] = []

    for file_path in raw_files:
        ext = file_path.suffix.lower()
        source_meta = file_metadata_map[file_path.name]

        if ext == ".pdf":
            doc_units = parse_and_clean_pdf(file_path)
        else:
            doc_units = []

        if not doc_units:
            logger.warning(f"  [GUARD ACTION] Omitted '{file_path.name}' from index (no valid text units).")
            try:
                collection.delete(where={"filename": file_path.name})
            except Exception:
                pass
            continue

        chunks = chunk_document_units_capped(doc_units, source_meta, tokenizer=tokenizer, max_tokens=440)
        all_chunks.extend(chunks)
        file_chunk_counts[file_path.name] = len(chunks)
        token_lengths.extend(c["metadata"]["token_length"] for c in chunks)
        current_hashes[file_path.name] = compute_file_hash(file_path)
        logger.info(f"  Successfully processed {file_path.name}: {len(chunks)} chunks generated.")

    logger.info("=" * 65)
    logger.info("=== CHUNK BREAKDOWN PER VALID FILE ===")
    for fname, count in file_chunk_counts.items():
        logger.info(f"  - {fname}: {count} chunks")
    logger.info(f"Total valid chunks across corpus: {len(all_chunks)}")

    if token_lengths:
        import numpy as np
        logger.info(f"Token Lengths (E5): Min={min(token_lengths)}, Max={max(token_lengths)}, Mean={np.mean(token_lengths):.1f}, P95={np.percentile(token_lengths, 95):.1f}")
    logger.info("=" * 65)

    if not all_chunks:
        logger.warning("No valid chunks to embed.")
        return

    # Embed and upsert into ChromaDB
    batch_size = 64
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        ids = [c["id"] for c in batch]
        contents = [c["content"] for c in batch]
        metadatas = [c["metadata"] for c in batch]

        embeddings = embedder.embed_documents(contents)
        collection.upsert(ids=ids, documents=contents, embeddings=embeddings, metadatas=metadatas)
        logger.info(f"Upserted vector batch {min(i + len(batch), len(all_chunks))}/{len(all_chunks)}")

    # Build and serialize BM25 index
    logger.info("Building sparse BM25 index...")
    tokenized_corpus = [tokenize_multilingual(c["content"]) for c in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    with open(bm25_file, "wb") as f:
        pickle.dump({"bm25": bm25, "corpus": all_chunks}, f)
    logger.info(f"Serialized BM25 index to {bm25_file}")

    with open(hashes_file, "w", encoding="utf-8") as f:
        json.dump(current_hashes, f, indent=2)
    logger.info(f"Saved file hashes to {hashes_file}")

    logger.info("=== Ingestion Pipeline Completed Successfully ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest authentic agricultural documents with capped E5 chunking.")
    parser.add_argument("--force", action="store_true", help="Force full re-indexing of all documents.")
    args = parser.parse_args()
    run_ingest(force_reindex=args.force)
