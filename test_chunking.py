from src.ingestion.pdf_loader import extract_text_from_pdf
from src.ingestion.chunking import split_documents


pdf_path = "data/papers/research_paper.pdf"

# Step 1: Extract PDF text
documents = extract_text_from_pdf(pdf_path)

print("Extracted pages:", len(documents))

# Step 2: Split extracted text
chunks = split_documents(documents)

print("Total chunks:", len(chunks))

# Step 3: Display first chunk
print("\nFirst chunk:")
print(chunks[0]["text"])

print("\nMetadata:")
print(chunks[0]["metadata"])
