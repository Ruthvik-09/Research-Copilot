
from src.retrieval.hybrid_retriever import hybrid_retrieve
from src.retrieval.vector_store import client
from src.generation.answer_generator import generate_answer
from src.generation.answer_validator import validate_answer

try:
    question = input("\nAsk a question about your research paper: ")

    print("\nRunning Hybrid Retrieval with RRF + Reranking...")

    # Retrieve relevant chunks
    results = hybrid_retrieve(question, limit=5)

    if not results:
        print("\nNo relevant information found in the research paper.")

    else:
        print("\nGenerating answer using Gemini...")

        # Extract actual chunks
        retrieved_chunks = [
            result["chunk"]
            for result in results
        ]

        # Generate answer
        answer = generate_answer(
            question,
            retrieved_chunks
        )

        print("\nValidating generated answer...")

        is_valid = validate_answer(
            question,
            answer,
            retrieved_chunks
        )

        print("\n" + "=" * 60)
        print("RESEARCH COPILOT ANSWER")
        print("=" * 60)

        if is_valid:
            print(answer)
            print("\nAnswer validation: PASSED")
        else:
            print("The generated answer could not be verified.")
            print("\nAnswer validation: FAILED")

finally:
    client.close()
