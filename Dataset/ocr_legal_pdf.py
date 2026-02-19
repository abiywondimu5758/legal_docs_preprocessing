"""
OCR Amharic text from a legal PDF using Google Cloud Vision and save results to JSON.

Requirements:
    pip install pymupdf google-cloud-vision tqdm

Usage:
    python ocr_legal_pdf.py /path/to/file.pdf

Behavior:
    - Uses PyMuPDF to render each page at 300 DPI into an in-memory PNG.
    - Sends each page image to Google Cloud Vision's document_text_detection
      with language_hints=["am"] for better Amharic support.
    - Collects page-level full_text_annotation.text into a dict:
          { "page_1": "...", "page_2": "...", ... }
    - Saves the dict as ocr_results.json in the same directory as the PDF.
    - Shows a tqdm progress bar over pages.

Credentials:
    Expects a service account file named 'service_account.json' in the same
    directory as this script. The script sets:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/.../service_account.json"
"""

import argparse
import io
import json
import os
import sys
import time
from typing import Dict

import fitz  # PyMuPDF
from google.cloud import vision
from google.api_core import exceptions as gcloud_exceptions
from tqdm import tqdm


SERVICE_ACCOUNT_FILENAME = "service_account.json"
DEFAULT_TIMEOUT_SECONDS = 60.0
MAX_RETRIES_PER_PAGE = 3
RETRY_BACKOFF_SECONDS = 5.0


def configure_credentials() -> None:
    """
    Ensure GOOGLE_APPLICATION_CREDENTIALS points to service_account.json
    in the same directory as this script.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sa_path = os.path.join(script_dir, SERVICE_ACCOUNT_FILENAME)

    if not os.path.isfile(sa_path):
        raise FileNotFoundError(
            f"Google Cloud service account file '{SERVICE_ACCOUNT_FILENAME}' "
            f"not found in directory: {script_dir}"
        )

    # Only overwrite if not already set, to respect existing config.
    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = sa_path


def load_pdf(path: str) -> fitz.Document:
    """Open the PDF and return the PyMuPDF Document, with basic error handling."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        doc = fitz.open(path)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to open PDF '{path}': {e}") from e

    if len(doc) == 0:
        raise ValueError(f"PDF '{path}' has no pages.")

    return doc


def render_page_to_png_bytes(doc: fitz.Document, page_index: int, dpi: int = 300) -> bytes:
    """
    Render a single page to PNG bytes at the given DPI.

    Uses in-memory BytesIO; does not write to disk.
    """
    try:
        page = doc[page_index]
    except IndexError as e:
        # This should not normally happen if we iterate correctly,
        # but we handle it explicitly as requested.
        raise IndexError(f"Page index {page_index} is out of range.") from e
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to load page {page_index}: {e}") from e

    # 72 DPI is default; scale to desired DPI.
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    try:
        pix = page.get_pixmap(matrix=matrix)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to render page {page_index}: {e}") from e

    # Export pixmap to PNG bytes in memory.
    try:
        with io.BytesIO() as buffer:
            buffer.write(pix.tobytes("png"))
            return buffer.getvalue()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to convert page {page_index} to PNG bytes: {e}") from e


def ocr_page_image_bytes(
    client: vision.ImageAnnotatorClient,
    image_bytes: bytes,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """
    Call Google Cloud Vision document_text_detection on the given image bytes.

    Includes retry logic for transient/network/timeouts.
    Returns the extracted text (may be empty string).
    """
    image = vision.Image(content=image_bytes)

    for attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
        try:
            response = client.document_text_detection(
                image=image,
                image_context={"language_hints": ["am"]},
                timeout=timeout,
            )

            if response.error.message:
                # Non-retryable API errors are surfaced immediately.
                raise RuntimeError(
                    f"Vision API error on attempt {attempt}: {response.error.message}"
                )

            if response.full_text_annotation and response.full_text_annotation.text:
                return response.full_text_annotation.text
            return ""  # No text found, but call succeeded.

        except gcloud_exceptions.DeadlineExceeded as e:
            if attempt == MAX_RETRIES_PER_PAGE:
                raise TimeoutError(
                    f"Vision API request timed out after {MAX_RETRIES_PER_PAGE} attempts."
                ) from e
            time.sleep(RETRY_BACKOFF_SECONDS)
        except (gcloud_exceptions.ServiceUnavailable, gcloud_exceptions.InternalServerError) as e:
            # Transient server-side errors: retry.
            if attempt == MAX_RETRIES_PER_PAGE:
                raise RuntimeError(
                    f"Vision API transient error persisted after {MAX_RETRIES_PER_PAGE} attempts: {e}"
                ) from e
            time.sleep(RETRY_BACKOFF_SECONDS)
        except Exception as e:  # noqa: BLE001
            # Other unexpected errors are not retried by default.
            raise RuntimeError(f"Unexpected error calling Vision API: {e}") from e

    # Should never reach here because we either return or raise above.
    return ""


def ocr_pdf_to_json(pdf_path: str) -> str:
    """
    Perform OCR on all pages of the given PDF and save ocr_results.json.

    Returns the path to the JSON file.
    """
    configure_credentials()

    doc = load_pdf(pdf_path)

    # Initialize Vision API client.
    try:
        client = vision.ImageAnnotatorClient()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to create Vision API client: {e}") from e

    num_pages = len(doc)
    results: Dict[str, str] = {}

    for page_index in tqdm(range(num_pages), desc="Processing pages", unit="page"):
        page_label = f"page_{page_index + 1}"
        try:
            image_bytes = render_page_to_png_bytes(doc, page_index, dpi=300)
            text = ocr_page_image_bytes(client, image_bytes)
        except (IndexError, TimeoutError, RuntimeError) as e:
            # Log to stderr and continue with empty text for this page.
            print(f"[WARN] Failed to process {page_label}: {e}", file=sys.stderr)
            text = ""

        results[page_label] = text

    # Determine output JSON path (same directory as the input PDF).
    pdf_dir = os.path.dirname(os.path.abspath(pdf_path)) or "."
    json_path = os.path.join(pdf_dir, "ocr_results.json")

    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to write JSON output '{json_path}': {e}") from e

    return json_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Google Cloud Vision OCR (Amharic) on a legal PDF."
    )
    parser.add_argument(
        "pdf_path",
        help="Path to the input PDF file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pdf_path = args.pdf_path

    try:
        output_path = ocr_pdf_to_json(pdf_path)
    except Exception as e:  # noqa: BLE001
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"OCR completed. Results saved to: {output_path}")


if __name__ == "__main__":
    main()

