import re
from typing import Dict, List

import pymupdf


class PDFExtractor:
    """Extract and pre-process text from pdf files"""

    def __init__(self):
        self.metadata = []

    def extract_from_file(self, pdf_path: str) -> List[Dict[str, any]]:
        doc = pymupdf.open(pdf_path)
        chunks = []

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()
            cleaned_text = self._clean_text(text)
            if cleaned_text.strip():
                chunks.append(
                    {
                        "text": cleaned_text,
                        "metadata": {
                            "source": pdf_path,
                            "page": page_num,
                            "total_pages": len(doc),
                        },
                    }
                )

        doc.close()
        return chunks

    def _clean_text(self, text: str) -> str:
        # Remove excessive new lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove excessive spaces
        text = re.sub(rf" {(2,)}", " ", text)
        # Remove common header/footer patterns
        text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
        # Strip leading and trailing white spaces
        text = text.strip()
        return text

    def extract_from_multiple(self, pdf_paths: List[str]) -> List[Dict[str, any]]:
        all_chunks = []
        for path in pdf_paths:
            print(f"Processing: {path}")
            chunks = self.extract_from_file(path)
            all_chunks.extend(chunks)
        return all_chunks
