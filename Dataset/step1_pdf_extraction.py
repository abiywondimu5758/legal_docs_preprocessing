"""
Step 1: PDF Text Extraction
Extracts raw text from PDF files while preserving document structure.
Uses pdfplumber with a PyMuPDF fallback (no OCR).
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Unicode: replacement character (bad extraction); Ethiopic block (Amharic, Tigrinya, etc.)
REPLACEMENT_CHAR = "\uFFFD"
ETHIOPIC_FIRST, ETHIOPIC_LAST = 0x1200, 0x137F

# Sanity check thresholds
SANITY_MAX_REPLACEMENT_RATIO = 0.05  # fail if more than 5% replacement chars
SANITY_MIN_CHARS_PER_PAGE = 50      # treat page as "empty" below this
SANITY_MIN_AMHARIC_RATIO_IF_EXPECTED = 0.01  # if we expect Amharic, at least 1% Ethiopic


def _sanity_check(full_text: str, per_page_texts: Optional[list] = None) -> Dict:
    """
    Amharic/Unicode sanity check on extracted text.
    Detects replacement characters (U+FFFD) and optionally empty or sparse Amharic sections.
    """
    if not full_text:
        return {
            "passed": False,
            "replacement_char_count": 0,
            "replacement_char_ratio": 1.0,
            "total_chars": 0,
            "amharic_char_count": 0,
            "amharic_ratio": 0.0,
            "empty_or_sparse_pages": 0,
            "message": "No text extracted.",
        }
    total = len(full_text)
    replacement_count = sum(1 for c in full_text if c == REPLACEMENT_CHAR)
    ethiopic_count = sum(1 for c in full_text if ETHIOPIC_FIRST <= ord(c) <= ETHIOPIC_LAST)
    replacement_ratio = replacement_count / total if total else 1.0
    amharic_ratio = ethiopic_count / total if total else 0.0

    empty_or_sparse_pages = 0
    if per_page_texts:
        for t in per_page_texts:
            if len(t.strip()) < SANITY_MIN_CHARS_PER_PAGE:
                empty_or_sparse_pages += 1

    passed = replacement_ratio <= SANITY_MAX_REPLACEMENT_RATIO
    if empty_or_sparse_pages and per_page_texts and len(per_page_texts) > 1:
        # If most pages are empty/sparse, consider it failed (likely scanned or bad extraction)
        sparse_ratio = empty_or_sparse_pages / len(per_page_texts)
        if sparse_ratio > 0.5:
            passed = False

    message = (
        "Sanity check passed."
        if passed
        else f"Sanity check failed: replacement_ratio={replacement_ratio:.4f}, empty_or_sparse_pages={empty_or_sparse_pages}."
    )

    return {
        "passed": passed,
        "replacement_char_count": replacement_count,
        "replacement_char_ratio": round(replacement_ratio, 4),
        "total_chars": total,
        "amharic_char_count": ethiopic_count,
        "amharic_ratio": round(amharic_ratio, 4),
        "empty_or_sparse_pages": empty_or_sparse_pages,
        "message": message,
    }


def _get_pdf_metadata(pdf_path: Path) -> Dict:
    """
    Extract PDF metadata using pypdf (similar to check_pdf_metadata.py).
    Returns a dictionary with metadata fields.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("pypdf not installed; skipping PDF metadata extraction.")
        return {"error": "pypdf not installed"}

    try:
        reader = PdfReader(pdf_path)
        metadata = reader.metadata  # returns a dictionary-like object
        
        if not metadata:
            return {"found": False, "message": "No metadata found."}
        
        # Convert metadata to a regular dict, handling keys like '/Title', '/Author', etc.
        metadata_dict = {}
        for key, value in metadata.items():
            # Remove leading '/' from keys for cleaner output
            clean_key = key.lstrip('/') if key.startswith('/') else key
            metadata_dict[clean_key] = str(value) if value is not None else None
        
        return {
            "found": True,
            "fields": metadata_dict,
        }
    except Exception as e:
        logger.warning(f"Failed to extract PDF metadata: {e}")
        return {"error": str(e)}


def _get_pdf_fonts_and_encodings(pdf_path: Path) -> Dict:
    """
    Extract font and encoding information using PyMuPDF (similar to check_pdf_metadata.py).
    Returns a dictionary with font and encoding statistics.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.warning("PyMuPDF (fitz) not installed; skipping font/encoding extraction.")
        return {"error": "PyMuPDF not installed"}

    try:
        doc = fitz.open(pdf_path)
        fonts = {}  # key: (font_name, encoding), value: count

        for page_index in range(len(doc)):
            page = doc[page_index]
            # The length of each item can vary, so index defensively.
            for font in page.get_fonts(full=True):
                # Known order in newer PyMuPDF:
                # [xref, ext, type, basefont, name, encoding, embedded, subset]
                basefont = font[3] if len(font) > 3 else None
                name = font[4] if len(font) > 4 else None
                encoding = font[5] if len(font) > 5 else None

                font_name = basefont or name or "Unknown"
                font_encoding = encoding or "Unknown"

                key = (font_name, font_encoding)
                fonts[key] = fonts.get(key, 0) + 1

        doc.close()

        if not fonts:
            return {"found": False, "message": "No fonts information found."}

        # Convert to list of dictionaries for JSON serialization
        font_list = [
            {
                "font_name": font_name,
                "encoding": encoding,
                "occurrences": count
            }
            for (font_name, encoding), count in fonts.items()
        ]

        return {
            "found": True,
            "fonts": font_list,
            "unique_font_count": len(font_list),
        }
    except Exception as e:
        logger.warning(f"Failed to extract font/encoding information: {e}")
        return {"error": str(e)}


# Column split: fraction of page width for left column (0.5 = half; can tune for gap detection later)
COLUMN_SPLIT_RATIO = 0.5


def _is_two_column_page_pdfplumber(page, center_ratio_threshold: float = 0.08) -> bool:
    """
    Heuristic detection of 1-column vs 2-column layout for a pdfplumber page.
    We count how many characters fall inside a vertical strip around the page center.
    If very few characters are in that strip, we assume a 2-column layout with a gutter.
    """
    try:
        chars = getattr(page, "chars", None)
    except Exception:
        chars = None

    if not chars:
        # If we cannot inspect characters, fall back to previous behavior (treat as 2 columns).
        return True

    w = getattr(page, "width", None)
    if not w or w <= 0:
        return True

    mid_lo = w * 0.45
    mid_hi = w * 0.55

    total_chars = 0
    center_chars = 0

    for ch in chars:
        x0 = ch.get("x0")
        x1 = ch.get("x1")
        if x0 is None or x1 is None:
            continue
        cx = 0.5 * (x0 + x1)
        total_chars += 1
        if mid_lo <= cx <= mid_hi:
            center_chars += 1

    if total_chars == 0:
        return True

    center_ratio = center_chars / total_chars
    return center_ratio < center_ratio_threshold


def _is_two_column_page_pymupdf(page, center_ratio_threshold: float = 0.08) -> bool:
    """
    Heuristic detection of 1-column vs 2-column layout for a PyMuPDF page.
    Uses words' bounding boxes and checks how many fall in a center strip.
    """
    try:
        words = page.get_text("words")
    except Exception:
        words = None

    if not words:
        return True

    rect = page.rect
    w = rect.width
    if not w or w <= 0:
        return True

    mid_lo = w * 0.45
    mid_hi = w * 0.55

    total_words = 0
    center_words = 0

    for wtuple in words:
        if len(wtuple) < 4:
            continue
        x0, _, x1, _ = wtuple[0], wtuple[1], wtuple[2], wtuple[3]
        cx = 0.5 * (x0 + x1)
        total_words += 1
        if mid_lo <= cx <= mid_hi:
            center_words += 1

    if total_words == 0:
        return True

    center_ratio = center_words / total_words
    return center_ratio < center_ratio_threshold


def _extract_page_column_aware_pdfplumber(page) -> str:
    """
    Extract page text in reading order.
    - If the page looks 2-column: extract left column then right column.
    - If it looks 1-column: extract the full page without splitting.
    """
    w = getattr(page, "width", 792)
    h = getattr(page, "height", 612)
    mid = w * COLUMN_SPLIT_RATIO
    try:
        if _is_two_column_page_pdfplumber(page):
            left = page.crop((0, 0, mid, h))
            right = page.crop((mid, 0, w, h))
            l_text = left.extract_text() or ""
            r_text = right.extract_text() or ""
            return (l_text.strip() + "\n\n" + r_text.strip()).strip()
        # One-column page: just use full-page extraction.
        return (page.extract_text() or "").strip()
    except Exception:
        return page.extract_text() or ""


def _extract_page_column_aware_pymupdf(page) -> str:
    """
    Extract page text in reading order.
    - If the page looks 2-column: extract left column then right column.
    - If it looks 1-column: extract the full page without splitting.
    """
    try:
        import fitz
    except ImportError:
        return page.get_text()
    rect = page.rect
    w, h = rect.width, rect.height
    mid = w * COLUMN_SPLIT_RATIO
    try:
        if _is_two_column_page_pymupdf(page):
            left_rect = fitz.Rect(0, 0, mid, h)
            right_rect = fitz.Rect(mid, 0, w, h)
            l_text = page.get_text(clip=left_rect)
            r_text = page.get_text(clip=right_rect)
            return (l_text.strip() + "\n\n" + r_text.strip()).strip()
        # One-column page: just use full-page extraction.
        return page.get_text().strip()
    except Exception:
        return page.get_text()


# Case boundary: Ethiopian cassation case number (የሰ.መ.ቁ. or የሰ/መ/ቁ/ + digits/slashes)
CASE_NUMBER_LINE = re.compile(r"\n\s*(የሰ[./]መ[./]ቁ[./]\s*[\dA-Za-z/]+)")


def _segment_into_cases(full_text: str) -> List[Dict]:
    """
    Split full_text (column-ordered stream) into cases by case-number boundaries.
    Cases can span columns and pages; boundaries are detected by content (case number lines).
    """
    if not full_text or not full_text.strip():
        return []
    # Find all match start positions for "case number at start of line"
    boundaries = [0]
    for m in CASE_NUMBER_LINE.finditer(full_text):
        # Start of this case is the start of the line containing the case number
        boundaries.append(m.start(1))
    boundaries.append(len(full_text))
    # De-duplicate and sort
    boundaries = sorted(set(boundaries))
    cases = []
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        segment = full_text[start:end].strip()
        if not segment:
            continue
        case_num = None
        num_m = re.search(r"የሰ[./]መ[./]ቁ[./]\s*[\dA-Za-z/]+", segment)
        if num_m:
            case_num = num_m.group(0).strip()
        cases.append({
            "case_index": len(cases) + 1,
            "text": segment,
            "char_count": len(segment),
            "start_offset": start,
            "end_offset": end,
            "detected_case_number": case_num,
        })
    # If no case boundaries found, treat whole text as one case (e.g. front matter or single case)
    if not cases and full_text.strip():
        cases.append({
            "case_index": 1,
            "text": full_text.strip(),
            "char_count": len(full_text.strip()),
            "start_offset": 0,
            "end_offset": len(full_text),
            "detected_case_number": None,
        })
    return cases


def _extract_with_pdfplumber(pdf_path: Path) -> Optional[Dict]:
    """Extract text using pdfplumber. Returns same structure as extract_text_from_pdf, or None on error."""
    try:
        import pdfplumber
    except ImportError:
        logger.warning("pdfplumber not installed; skipping pdfplumber extraction.")
        return None

    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            pages = []
            full_text_parts = []
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = _extract_page_column_aware_pdfplumber(page)
                pages.append({
                    "page_number": page_num,
                    "text": page_text,
                    "char_count": len(page_text),
                    "page_width": getattr(page, "width", None),
                    "page_height": getattr(page, "height", None),
                })
                full_text_parts.append(page_text)
            full_text = "\n\n".join(full_text_parts)
            cases = _segment_into_cases(full_text)
            
            # Add deep metadata checking
            pdf_metadata = _get_pdf_metadata(pdf_path)
            fonts_encodings = _get_pdf_fonts_and_encodings(pdf_path)
            
            return {
                "source_file": str(pdf_path),
                "total_pages": total_pages,
                "pages": pages,
                "full_text": full_text,
                "cases": cases,
                "extraction_metadata": {
                    "total_pages": total_pages,
                    "total_characters": len(full_text),
                    "engine_used": "pdfplumber",
                    "case_count": len(cases),
                    "pdf_metadata": pdf_metadata,
                    "fonts_and_encodings": fonts_encodings,
                },
            }
    except Exception as e:
        logger.warning("pdfplumber extraction failed: %s", e)
        return None


def _extract_with_pymupdf(pdf_path: Path) -> Optional[Dict]:
    """Extract text using PyMuPDF (fitz). Returns same structure, or None on error."""
    try:
        import fitz
    except ImportError:
        logger.warning("PyMuPDF (fitz) not installed; skipping PyMuPDF extraction.")
        return None

    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        pages = []
        full_text_parts = []
        for page_num in range(total_pages):
            page = doc[page_num]
            page_text = _extract_page_column_aware_pymupdf(page)
            full_text_parts.append(page_text)
            pages.append({
                "page_number": page_num + 1,
                "text": page_text,
                "char_count": len(page_text),
                "page_width": page.rect.width,
                "page_height": page.rect.height,
            })
        doc.close()
        full_text = "\n\n".join(full_text_parts)
        cases = _segment_into_cases(full_text)
        
        # Add deep metadata checking
        pdf_metadata = _get_pdf_metadata(pdf_path)
        fonts_encodings = _get_pdf_fonts_and_encodings(pdf_path)
        
        return {
            "source_file": str(pdf_path),
            "total_pages": total_pages,
            "pages": pages,
            "full_text": full_text,
            "cases": cases,
            "extraction_metadata": {
                "total_pages": total_pages,
                "total_characters": len(full_text),
                "engine_used": "pymupdf",
                "case_count": len(cases),
                "pdf_metadata": pdf_metadata,
                "fonts_and_encodings": fonts_encodings,
            },
        }
    except Exception as e:
        logger.warning("PyMuPDF extraction failed: %s", e)
        return None


def extract_text_from_pdf(pdf_path: str) -> Dict:
    """
    Extract text from a PDF file while preserving structure.
    Tries pdfplumber first; if that fails, falls back to PyMuPDF.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Dictionary containing extracted text and metadata (includes engine_used and sanity_check)
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    logger.info("Starting text extraction from: %s", pdf_path.name)

    # 1) Try pdfplumber first
    data = _extract_with_pdfplumber(pdf_path)
    if data:
        logger.info("Using pdfplumber.")
        # Attach basic sanity check information
        per_page = [p["text"] for p in data.get("pages", [])] if data.get("pages") else None
        data["extraction_metadata"]["sanity_check"] = _sanity_check(data.get("full_text", "") or "", per_page)
        data["extraction_metadata"]["fallback_used"] = False
        return data

    # 2) Try PyMuPDF
    data = _extract_with_pymupdf(pdf_path)
    if data:
        logger.info("Using PyMuPDF (fallback).")
        per_page = [p["text"] for p in data.get("pages", [])] if data.get("pages") else None
        data["extraction_metadata"]["sanity_check"] = _sanity_check(data.get("full_text", "") or "", per_page)
        data["extraction_metadata"]["fallback_used"] = True
        return data

    # If neither engine worked, raise
    raise RuntimeError(
        "No extraction engine succeeded. Install pdfplumber and/or PyMuPDF (fitz)."
    )


def save_extracted_text(extracted_data: Dict, output_path: Optional[str] = None) -> str:
    """
    Save extracted text to a JSON file.
    
    Args:
        extracted_data: Dictionary containing extracted text
        output_path: Optional path for output file. If None, generates from source file name.
        
    Returns:
        Path to the saved output file
    """
    if output_path is None:
        source_file = Path(extracted_data["source_file"])
        # Normalize the base name: replace spaces with underscores,
        # e.g. "volume 4.pdf" -> "volume_4_extracted.json"
        normalized_stem = source_file.stem.replace(" ", "_")
        output_path = source_file.parent / f"{normalized_stem}_extracted.json"
    else:
        output_path = Path(output_path)
    
    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(extracted_data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Extracted text saved to: {output_path}")
    return str(output_path)


def save_text_only(extracted_data: Dict, output_path: Optional[str] = None) -> str:
    """
    Save only the full text to a plain text file.
    
    Args:
        extracted_data: Dictionary containing extracted text
        output_path: Optional path for output file. If None, generates from source file name.
        
    Returns:
        Path to the saved output file
    """
    if output_path is None:
        source_file = Path(extracted_data["source_file"])
        # Keep naming consistent with JSON output: replace spaces with underscores
        normalized_stem = source_file.stem.replace(" ", "_")
        output_path = source_file.parent / f"{normalized_stem}_extracted.txt"
    else:
        output_path = Path(output_path)
    
    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(extracted_data["full_text"])
    
    logger.info(f"Text-only file saved to: {output_path}")
    return str(output_path)


def process_pdf(
    pdf_path: str,
    output_dir: Optional[str] = None,
    save_text_file: bool = False,
) -> Dict:
    """
    Complete Step 1 processing: extract text and save results.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Optional directory for output files. If None, uses PDF directory.
        save_text_file: Whether to save a plain text version (default: False, only JSON is saved)
        
    Returns:
        Dictionary containing extracted data
    """
    pdf_path = Path(pdf_path)
    
    if output_dir is None:
        output_dir = pdf_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract text (no OCR path)
    extracted_data = extract_text_from_pdf(pdf_path)
    
    # Save JSON output (with normalized naming: underscores instead of spaces)
    normalized_stem = pdf_path.stem.replace(" ", "_")
    json_output = output_dir / f"{normalized_stem}_extracted.json"
    save_extracted_text(extracted_data, json_output)
    
    # Save text file if requested (disabled by default)
    if save_text_file:
        txt_output = output_dir / f"{normalized_stem}_extracted.txt"
        save_text_only(extracted_data, txt_output)
    
    return extracted_data


if __name__ == "__main__":
    import sys

    # If arguments are provided, keep the original single-file behavior for flexibility.
    if len(sys.argv) >= 2:
        pdf_file = sys.argv[1]
        output_directory = sys.argv[2] if len(sys.argv) > 2 else None

        try:
            result = process_pdf(
                pdf_file,
                output_directory,
            )
            print("\nExtraction successful!")
            print(f"Total pages: {result['total_pages']}")
            print(f"Total characters: {result['extraction_metadata']['total_characters']}")
            print(f"Cases: {len(result.get('cases', []))}")
        except Exception as e:
            logger.error(f"Failed to process PDF: {str(e)}")
            sys.exit(1)
    else:
        # Batch mode: automatically process all PDFs in the Cassation Bench Decision Volumes folder
        base_dir = Path(__file__).resolve().parent
        volumes_dir = base_dir / "Cassation Bench Decision Volumes"
        extracted_dir = base_dir / "extracted"
        extracted_dir.mkdir(parents=True, exist_ok=True)

        if not volumes_dir.exists():
            logger.error(f"Volumes directory not found: {volumes_dir}")
            sys.exit(1)

        pdf_files = sorted(volumes_dir.glob("*.pdf"))
        if not pdf_files:
            logger.error(f"No PDF files found in {volumes_dir}")
            sys.exit(1)

        logger.info(f"Found {len(pdf_files)} PDF(s) in {volumes_dir}")

        for pdf_file in pdf_files:
            logger.info(f"Processing PDF: {pdf_file.name}")
            try:
                process_pdf(str(pdf_file), str(extracted_dir))
            except Exception as e:
                logger.error(f"Failed to process {pdf_file.name}: {e}")

        print(f"\nFinished extracting all PDFs into: {extracted_dir}")
