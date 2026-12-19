import re 
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel , Field, field_validator
from src.retrieval.hybrid_retriever import hybrid_retrieve
from src.generation.answer_generator import generate_answer
from src.generation.answer_validator import validate_answer

app = FastAPI(
    title="Research Copilot API",
    description="An AI-powered research paper question-answering system",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000,
        json_schema_extra={
            "examples": ["What is the average maturity of a follicle?"]
        }
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Question cannot contain only spaces.")

        return value


@app.get("/")
def home():
    return {
        "message": "Welcome to Research Copilot API",
        "status": "running"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        question = request.question

        # 1. Hybrid Retrieval
        results = hybrid_retrieve(question, limit=5)

        if not results:
            return {
                "question": question,
                "answer": "The answer is not available in the provided document.",
                "sources": [],
                "validation": "NOT_PERFORMED"
            }

        # 2. Extract actual chunks
        retrieved_chunks = [
            result["chunk"]
            for result in results
        ]

        # 3. Generate answer
        answer = generate_answer(
            question,
            retrieved_chunks
        )

        # 4. Validate generated answer
        is_valid = validate_answer(
            question,
            answer,
            retrieved_chunks
        )

        if not is_valid:
            return {
                "question": question,
                "answer": "The generated answer could not be verified against the document.",
                "sources": [],
                "validation": "FAILED"
            }

        # 5. Extract source citations
        # Extract citations from the generated answer
        citation_pattern = r"\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]"
        citations = re.findall(citation_pattern, answer)

        # Keep only citations that match retrieved chunks
        retrieved_source_pages = {
            (chunk["metadata"]["source"], chunk["metadata"]["page"])
            for chunk in retrieved_chunks
        }

        sources = []
        seen_sources = set()

        for source, page in citations:
            source_key = (source.strip(), int(page))

            if source_key in retrieved_source_pages and source_key not in seen_sources:
                sources.append({
                    "source": source_key[0],
                    "page": source_key[1]
                })
                seen_sources.add(source_key)

        # 6. Return final response

        if not sources:
            return {
                "question": question,
                "answer": "The generated answer could not be verified because no valid citations were found.",
                "sources": [],
                "validation": "FAILED"
            }

        # 7. Return final response
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "validation": "PASSED"
        }

    except Exception as e:
        print(f"Error processing question: {e}")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your question."
        )
