from src.ingestion.embedding import generate_query_embedding
from src.retrieval.vector_store import client, COLLECTION_NAME


SIMILARITY_THRESHOLD = 0.50


def retrieve_chunks(question, limit=5):

    # Generate query embedding
    query_vector = generate_query_embedding(question)

    # Search Qdrant
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True
    )

    # Filter using similarity threshold
    relevant_chunks = [
        point for point in results.points
        if point.score >= SIMILARITY_THRESHOLD
    ]

    return relevant_chunks