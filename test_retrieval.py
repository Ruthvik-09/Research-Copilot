from src.ingestion.embedding import generate_query_embedding
from src.retrieval.vector_store import client, COLLECTION_NAME

try:
    question = input("Ask a question about your research paper: ")

    print("\nGenerating question embedding...")
    query_vector = generate_query_embedding(question)

    print("\nSearching Qdrant...")

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=5,
        with_payload=True
    )

    print("\nTop 5 relevant chunks:\n")

    for index, point in enumerate(results.points, start=1):
        print(f"\n--- Result {index} ---")
        print("Similarity score:", round(point.score, 4))
        print("Source:", point.payload["source"])
        print("Page:", point.payload["page"])
        print("Text:", point.payload["text"][:500])

finally:
    client.close()