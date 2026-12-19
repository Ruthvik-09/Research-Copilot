from src.ingestion.pdf_loader import extract_text_from_pdf
from src.ingestion.chunking import split_documents
from src.ingestion.embedding import generate_embedding

pdf_path = "data/papers/research_paper.pdf"

documents = extract_text_from_pdf(pdf_path)
chunks = split_documents(documents)

# Generate embedding for the first chunk
first_chunk = chunks[0]["text"]

vector = generate_embedding(first_chunk)

print("Embedding generated successfully!")
print("Vector dimensions:", len(vector))
print("First 10 vector values:", vector[:10])
