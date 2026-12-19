
RELEVANCE_THRESHOLD = -5.0


def filter_relevant_chunks(reranked_results):

    if not reranked_results:
        return []

    # Get the highest reranker score
    best_score = reranked_results[0]["reranker_score"]

    # Reject weakly related results
    if best_score < RELEVANCE_THRESHOLD:
        return []

    return reranked_results
