from rank_bm25 import BM25Okapi

from src.ingestion.pdf_loader import extract_text_from_pdf
from src.ingestion.chunking import split_documents


def create_bm25_index():

    # 1. Extract text from PDF
    documents = extract_text_from_pdf(
        "data/papers/research_paper.pdf"
    )

    # 2. Split documents into chunks
    chunks = split_documents(documents)

    # 3. Tokenize each chunk
    tokenized_chunks = [
        chunk["text"].lower().split()
        for chunk in chunks
    ]

    # 4. Create BM25 index
    bm25 = BM25Okapi(tokenized_chunks)

    return bm25, chunks


def retrieve_bm25(question, bm25, chunks, limit=5):

    # Tokenize user question
    tokenized_question = question.lower().split()

    # Calculate BM25 scores
    scores = bm25.get_scores(tokenized_question)

    # Get top matching chunk indices
    top_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )[:limit]

    # Return matching chunks with their scores
    results = [
        {
            "chunk": chunks[index],
            "score": float(scores[index])
        }
        for index in top_indices
        if scores[index] > 0
    ]

    return results
