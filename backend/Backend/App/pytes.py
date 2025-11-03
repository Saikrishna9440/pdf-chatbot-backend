import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import re
import os

class OCR_Pdf_Parser:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

    def Text_Extraction(self):
        """Extract text page by page using OCR (English only)."""
        all_pages = []
        with fitz.open(self.pdf_path) as doc:
            total_pages = len(doc)
            for i, page in enumerate(doc, start=1):
                print(f"\n[INFO] Processing page {i}/{total_pages}...")

                # Convert PDF page to image
                pix = page.get_pixmap(dpi=300)
                img = Image.open(io.BytesIO(pix.tobytes("png")))

                # OCR text
                text = pytesseract.image_to_string(img, lang='eng', config="--psm 6")

                # Clean unwanted footers
                cleaned_text = self.remove_footer(text)

                # ✅ Include source PDF path for later use
                all_pages.append({
                    "page_number": i,
                    "text": cleaned_text,
                    "source": self.pdf_path
                })

        return all_pages

    def remove_footer(self, text):
        """Remove common footer patterns like page numbers or copyright."""
        lines = text.strip().split("\n")
        lines = [line.strip() for line in lines if line.strip()]
        if not lines:
            return text

        footer_patterns = [
            r"^page\s*\d+",
            r"^\d+\s*/\s*\d+$",
            r"^\d+$",
            r"copyright",
        ]

        cleaned_lines = lines[:-2]
        for line in lines[-2:]:
            if not any(re.search(pat, line, re.IGNORECASE) for pat in footer_patterns):
                cleaned_lines.append(line)

        return "\n".join(cleaned_lines)


if __name__ == "__main__":
    pdf_path = input("Enter the path of your PDF file: ").strip().strip('"').strip("'")
    ocr = OCR_Pdf_Parser(pdf_path)
    pages = ocr.Text_Extraction()

    for page in pages:
        print(f"\n--- Page {page['page_number']} ---")
        print(page['text'])
        print(f"Source: {os.path.basename(page['source'])}")  # ✅ shows PDF name
        print("-" * 60)
