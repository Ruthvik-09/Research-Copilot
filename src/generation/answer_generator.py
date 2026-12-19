from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def generate_answer(question, retrieved_chunks):

    context = ""

    for chunk in retrieved_chunks:
        context += f"""
        Source: {chunk['metadata']['source']}
        Page: {chunk['metadata']['page']}
        Content: {chunk['text']}
        """

    prompt = f"""
    You are a research paper assistant.

    Answer the user's question using ONLY the provided context.

    Rules:
    1. Do not invent information.
    2. If the context does not contain the answer,
       say that the answer is not available in the provided document.
    3. Provide clear and simple explanations.
    4. Cite every factual claim using the exact source and page
       number provided in the context.
    5. Never invent or guess page numbers.
    6. If multiple pages support the answer, cite all relevant pages.
    7. Format citations like [Source: research_paper.pdf, Page: 5].

    Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text