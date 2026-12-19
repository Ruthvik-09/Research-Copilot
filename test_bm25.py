from src.retrieval.bm25_retriever import (
    create_bm25_index,
    retrieve_bm25
)

print("Creating BM25 index...")

bm25, chunks = create_bm25_index()

print(f"BM25 index created successfully!")
print(f"Total indexed chunks: {len(chunks)}")

question = input("\nAsk a question about your research paper: ")

print("\nSearching using BM25...")

results = retrieve_bm25(
    question,
    bm25,
    chunks,
    limit=5
)

print(f"\nRelevant chunks found: {len(results)}")

for index, result in enumerate(results, start=1):

    chunk = result["chunk"]

    print("\n" + "=" * 60)
    print(f"RESULT {index}")
    print("=" * 60)

    print("BM25 Score:", round(result["score"], 4))
    print("Source:", chunk["metadata"]["source"])
    print("Page:", chunk["metadata"]["page"])
    print("Content:", chunk["text"][:500])
