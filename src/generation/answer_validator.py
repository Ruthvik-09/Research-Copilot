
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def validate_answer(question, answer, retrieved_chunks):

    context = ""

    for chunk in retrieved_chunks:
        context += f"""
        Source: {chunk['metadata']['source']}
        Page: {chunk['metadata']['page']}
        Content: {chunk['text']}
        """

    prompt = f"""
    You are a strict answer validation system.

    Your task is to determine whether the generated answer
    correctly answers the user's question using ONLY the
    retrieved research paper context.

    User Question:
    {question}

    Retrieved Context:
    {context}

    Generated Answer:
    {answer}

    Follow these validation rules:

    1. Identify exactly what information the question requests.

    2. Check whether the generated answer directly addresses
       that requested information.

    3. Merely mentioning related terms or discussing the
       surrounding topic does NOT count as answering.

    4. Every factual claim must be supported by the context.

    5. If the document does not contain enough information
       to answer the question, an answer that clearly admits
       this limitation is acceptable.

    6. Reject answers that present related information as
       though it directly answers the question.

    Return VALID only if all applicable conditions are met.

    Otherwise return INVALID.

    Return ONLY one word: VALID or INVALID.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    result = response.text.strip().upper()

    if result == "VALID":
        return True

    return False
