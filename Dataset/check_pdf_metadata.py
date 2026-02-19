# pip install pypdf pymupdf

from pypdf import PdfReader
import fitz  # PyMuPDF


def print_pdf_metadata(path):
    reader = PdfReader(path)
    metadata = reader.metadata  # returns a dictionary-like object

    print(f"Metadata for: {path}")
    if not metadata:
        print("No metadata found.")
    else:
        for key, value in metadata.items():
            # keys look like '/Title', '/Author', etc.
            print(f"{key}: {value}")


def print_pdf_fonts_and_encodings(path):
    print("\nFonts and encodings:")
    doc = fitz.open(path)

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

    if not fonts:
        print("No fonts information found.")
        return

    for (font_name, encoding), count in fonts.items():
        print(f"- Font: {font_name}, Encoding: {encoding}, Occurrences: {count}")


if __name__ == "__main__":
    # Replace with your PDF file path
    pdf_path = "Cassation Bench Decision Volumes/volume 1-3.pdf"

    print_pdf_metadata(pdf_path)
    print_pdf_fonts_and_encodings(pdf_path)
