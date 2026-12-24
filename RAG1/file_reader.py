from pymupdf import open
import re
from typing import List
from pathlib import Path


def extract_paragraphs(pdf_path: str | Path) -> List[str]:
    """Extract paragraphs from a PDF."""

    doc = open(pdf_path)
    paragraphs = []

    for page in doc:
        blocks = page.get_text("blocks")
        blocks = sorted(blocks, key=lambda b: (b[1], b[0]))

        for block in blocks:
            text = block[4]
            text = re.sub(r"\s+", " ", text).strip()

            if text:
                paragraphs.append(text)

    doc.close()
    return paragraphs


result = extract_paragraphs("./pdfs/Penguins.pdf")

print("Total paragraphs:", len(result))