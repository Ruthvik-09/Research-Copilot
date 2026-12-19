import pymupdf
from pathlib import Path


def extract_text_from_pdf(pdf_path: str):
    """
    Extract text from a PDF document page by page.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents = []

    with pymupdf.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            document = {
                "text": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number
                }
            }

            documents.append(document)

    return documents


if __name__ == "__main__":

    pdf_file = "data/papers/research_paper.pdf"

    pages = extract_text_from_pdf(pdf_file)

    print(f"Total pages extracted: {len(pages)}")

    for page in pages[:2]:
        print("\n-------------------------")
        print("Metadata:", page["metadata"])
        print(page["text"][:500])
