
import json
from src.retrieval.vector_store import close_vector_store
from src.retrieval.hybrid_retriever import hybrid_retrieve
from src.generation.answer_generator import generate_answer
from src.generation.answer_validator import validate_answer

try:
    with open("evaluation_questions.json", "r") as file:
        test_cases = json.load(file)


    total_tests = len(test_cases)
    passed = 0
    failed = 0


    for index, test in enumerate(test_cases, start=1):

        question = test["question"]
        expected = test["expected"]

        print("\n" + "=" * 50)
        print(f"TEST CASE {index}")
        print("=" * 50)

        print(f"Question: {question}")
        print(f"Expected: {expected}")

        results = hybrid_retrieve(question, limit=5)

        if not results:
            actual = "UNANSWERABLE"

        else:
            chunks = [result["chunk"] for result in results]

            answer = generate_answer(question, chunks)

            is_valid = validate_answer(question, answer, chunks)
            print(f"\nGenerated Answer:\n{answer}")
            print(f"\nValidator Decision: {is_valid}")

            if is_valid:
                actual = "ANSWERABLE"
            else:
                actual = "INSUFFICIENT_CONTEXT"

        print(f"Actual: {actual}")

        if expected == actual:
            print("Result: PASS")
            passed += 1
        else:
            print("Result: FAIL")
            failed += 1


    accuracy = (passed / total_tests) * 100 if total_tests else 0

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)

    print(f"Total tests : {total_tests}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print(f"Accuracy    : {accuracy:.2f}%")
finally:
    close_vector_store()