from sentence_transformers import CrossEncoder

RERANKER_THRESHOLD = 0.0

# Load the pretrained reranking model
reranker_model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_chunks(question, chunks, limit=5):

    # Prepare question and document pairs
    pairs = []

    for chunk in chunks:
        text = chunk["text"]
        pairs.append([question, text])

    # Calculate relevance scores
    scores = reranker_model.predict(pairs)

    # Combine chunks with their scores
    ranked_results = []

    for chunk, score in zip(chunks, scores):
        ranked_results.append({
            "chunk": chunk,
            "reranker_score": float(score)
        })

    # Sort by relevance score
    ranked_results.sort(
        key=lambda item: item["reranker_score"],
        reverse=True
    )

    # Filter irrelevant chunks
    relevant_results = [
        result for result in ranked_results
        if result["reranker_score"] >= RERANKER_THRESHOLD
    ]

    print("\nReranker scores:")
    for result in ranked_results:
        print(
            result["reranker_score"],
            result["chunk"]["metadata"]["page"]
        )

    return ranked_results[:limit]
