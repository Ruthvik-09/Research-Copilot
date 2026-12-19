from src.retrieval.reranker import rerank_chunks
from src.retrieval.retriever import retrieve_chunks
from src.retrieval.bm25_retriever import (
    create_bm25_index,
    retrieve_bm25
)
from src.retrieval.relevance_checker import filter_relevant_chunks

SIMILARITY_THRESHOLD = 0.50

# Create BM25 index
bm25, bm25_chunks = create_bm25_index()


def hybrid_retrieve(question, limit=5):

    # 1. Dense Retrieval
    dense_results = retrieve_chunks(question, limit=10)

    if not dense_results:
        return []

    # 2. BM25 Retrieval
    bm25_results = retrieve_bm25(
        question,
        bm25,
        bm25_chunks,
        limit=10
    )

    # 3. Reciprocal Rank Fusion
    fused_results = reciprocal_rank_fusion(
        dense_results,
        bm25_results,
        limit=10
    )

    # 4. Retrieve actual chunk content
    chunk_lookup = {
        (
            chunk["metadata"]["source"],
            chunk["metadata"]["page"],
            chunk["metadata"]["chunk_id"]
        ): chunk["text"]
        for chunk in bm25_chunks
    }

    candidates = []

    for key, rrf_score in fused_results:
        if key in chunk_lookup:
            candidates.append({
                "text": chunk_lookup[key],
                "metadata": {
                    "source": key[0],
                    "page": key[1],
                    "chunk_id": key[2]
                },
                "rrf_score": rrf_score
            })

    # 5. Rerank candidates
    reranked_results = rerank_chunks(
        question,
        candidates,
        limit=limit
    )
    # Validate relevance
    relevant_results = filter_relevant_chunks(
        reranked_results
    )

    return relevant_results


def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    k=60,
    limit=5
):
    scores = {}

    # Process Dense Retrieval results
    for rank, result in enumerate(dense_results, start=1):

        payload = result.payload

        key = (
            payload["source"],
            payload["page"],
            payload["chunk_id"]
        )

        scores[key] = scores.get(key, 0) + (
            1 / (k + rank)
        )

    # Process BM25 results
    for rank, result in enumerate(bm25_results, start=1):

        metadata = result["chunk"]["metadata"]

        key = (
            metadata["source"],
            metadata["page"],
            metadata["chunk_id"]
        )

        scores[key] = scores.get(key, 0) + (
            1 / (k + rank)
        )

    # Sort after processing BOTH retrieval results
    ranked_results = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_results[:limit]
