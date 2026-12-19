from src.retrieval.vector_store import (
    client,
    create_collection,
    COLLECTION_NAME
)

try:
    create_collection()

    info = client.get_collection(COLLECTION_NAME)

    print("Collection name:", COLLECTION_NAME)
    print("Vector configuration:", info.config.params.vectors)
    print("Qdrant connection successful!")

finally:
    client.close()
    print("Qdrant client closed successfully!")
