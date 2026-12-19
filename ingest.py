from src.ingestion.pdf_loader import extract_text_from_pdf
from src.ingestion.chunking import split_documents
from src.ingestion.embedding import generate_embeddings
from src.retrieval.vector_store import (
    client,
    create_collection,
    store_chunks
)

PDF_PATH = "data/papers/research_paper.pdf"

try:
    # Step 1: Extract PDF text
    print("\nExtracting PDF text...")
    documents = extract_text_from_pdf(PDF_PATH)
    print("Pages extracted:", len(documents))

    # Step 2: Split into chunks
    print("\nSplitting documents...")
    chunks = split_documents(documents)
    print("Total chunks:", len(chunks))

    # Step 3: Generate embeddings
    print("\nGenerating embeddings...")
    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    # Step 4: Create Qdrant collection
    print("\nPreparing Qdrant...")
    create_collection()

    # Step 5: Store chunks and embeddings
    print("\nStoring data in Qdrant...")
    store_chunks(chunks, embeddings)

    # Step 6: Verify storage
    info = client.get_collection("research_papers")

    print("\nINGESTION COMPLETED!")
    print("Total stored points:", info.points_count)

finally:
    client.close()
