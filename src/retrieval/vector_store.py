from qdrant_client import QdrantClient, models

client = QdrantClient(path="qdrant_db")

COLLECTION_NAME = "research_papers"


def create_collection():
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=768,
                distance=models.Distance.COSINE
            )
        )
        print("Collection created successfully!")
    else:
        print("Collection already exists!")


def store_chunks(chunks, embeddings):
    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count mismatch!")

    points = []

    for index, (chunk, vector) in enumerate(
        zip(chunks, embeddings)
    ):
        point = models.PointStruct(
            id=index + 1,
            vector=vector,
            payload={
                "text": chunk["text"],
                "source": chunk["metadata"]["source"],
                "page": chunk["metadata"]["page"],
                "chunk_id": chunk["metadata"]["chunk_id"]
            }
        )

        points.append(point)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"Successfully stored {len(points)} chunks!")

def close_vector_store():
    client.close()
    print("Qdrant client closed successfully!")
