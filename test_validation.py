from src.generation.answer_validator import validate_answer
from src.retrieval.hybrid_retriever import hybrid_retrieve
from src.retrieval.vector_store import client

try:
    question = "What is the function of granulosa cells?"

    print("\nRetrieving relevant chunks...")

    results = hybrid_retrieve(question, limit=5)

    retrieved_chunks = [
        result["chunk"]
        for result in results
    ]

    # Test 1: A supported answer
    good_answer = """
    Granulosa cells are arranged in layers around
    the oocyte and participate in follicular maturation.
    """

    print("\nTesting a supported answer...")

    result1 = validate_answer(
        question,
        good_answer,
        retrieved_chunks
    )

    print("Supported answer:", result1)

    # Test 2: An unrelated answer
    bad_answer = """
    Granulosa cells are responsible for producing
    red blood cells in the bone marrow.
    """

    print("\nTesting an unsupported answer...")

    result2 = validate_answer(
        question,
        bad_answer,
        retrieved_chunks
    )

    print("Unsupported answer:", result2)

finally:
    client.close()
