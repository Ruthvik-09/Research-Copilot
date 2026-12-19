from src.retrieval.retriever import retrieve_chunks
from src.retrieval.vector_store import client
from src.generation.answer_generator import generate_answer


try:
    question = input("\nAsk a question about your research paper: ")

    print("\nRetrieving relevant information...")

    retrieved_chunks = retrieve_chunks(question)

    print("Relevant chunks:", len(retrieved_chunks))

    if not retrieved_chunks:
        print("\nNo sufficiently relevant information found.")
        print("The answer is not available in the provided document.")

    else:
        print("\nGenerating answer using Gemini...")

        answer = generate_answer(question, retrieved_chunks)

        print("\n" + "=" * 60)
        print("RESEARCH COPILOT ANSWER")
        print("=" * 60)

        print(answer)

finally:
    client.close()