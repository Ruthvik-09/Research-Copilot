from src.ingestion.pdf_loader import extract_text_from_pdf
from src.ingestion.chunking import split_documents
from src.ingestion.embedding import generate_embedding

pdf_path = "data/papers/research_paper.pdf"

# Extract PDF text
documents = extract_text_from_pdf(pdf_path)

# Split into chunks
chunks = split_documents(documents)

# Generate embeddings
embedded_chunks = []

for index, chunk in enumerate(chunks):
    vector = generate_embedding(chunk["text"])

    embedded_chunks.append({
        "text": chunk["text"],
        "metadata": chunk["metadata"],
        "embedding": vector
    })

    print(f"Embedded chunk {index + 1}/{len(chunks)}")

print("\nEmbedding process completed!")
print("Total embedded chunks:", len(embedded_chunks))
print("Vector dimensions:", len(embedded_chunks[0]["embedding"]))
