import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import re

class OCR_Pdf_Parser:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

    # --- Extract text using OCR (English only) ---
    def Text_Extraction(self):
        all_pages = []
        with fitz.open(self.pdf_path) as doc:
            for i, page in enumerate(doc, start=1):
                print(f"\n[INFO] Processing page {i}/{len(doc)}...")

                # Convert PDF page to image
                pix = page.get_pixmap(dpi=300)
                img = Image.open(io.BytesIO(pix.tobytes("png")))

                # OCR to extract text (English only)
                text = pytesseract.image_to_string(img, lang='eng', config="--psm 6")

                # Clean only footers
                cleaned_text = self.remove_footer(text)

                # Append as dictionary with page number
                all_pages.append({"page_number": i, "text": cleaned_text})

        return all_pages

    # --- Remove common footer patterns ---
    def remove_footer(self, text):
        lines = text.strip().split("\n")

        # Remove empty or whitespace-only lines
        lines = [line.strip() for line in lines if line.strip()]

        if not lines:
            return text

        # Remove last 1–2 lines if they look like a footer (page numbers or repeated text)
        footer_patterns = [
            r"^page\s*\d+",       # e.g., Page 1, page 12
            r"^\d+\s*/\s*\d+$",   # e.g., 1/12, 3/20
            r"^\d+$",             # just a number at the bottom
            r"copyright",          # lines with copyright
        ]

        cleaned_lines = lines[:-2]  # keep all except last 2
        for line in lines[-2:]:
            if not any(re.search(pat, line, re.IGNORECASE) for pat in footer_patterns):
                cleaned_lines.append(line)

        return "\n".join(cleaned_lines)


if __name__ == "__main__":
    pdf_path = input("Enter the path of your PDF file: ").strip().strip('"').strip("'")
    ocr = OCR_Pdf_Parser(pdf_path)
    pages = ocr.Text_Extraction()

    # Print all pages with page numbers
    for page in pages:
        print(f"\n--- Page {page['page_number']} ---")
        print(page['text'])
        print("-" * 60)
