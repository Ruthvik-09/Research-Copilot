import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found!")

client = genai.Client(api_key=api_key)


def generate_embedding(text: str):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
    )

    return response.embeddings[0].values


def generate_embeddings(texts: list[str], batch_size=16):
    cache_path = Path("embeddings_cache.json")

    # Load previously completed embeddings
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            all_embeddings = json.load(f)
    else:
        all_embeddings = []

    if len(all_embeddings) > len(texts):
        raise ValueError("Cache contains more embeddings than input chunks!")

    print(f"Already embedded: {len(all_embeddings)}/{len(texts)}")

    while len(all_embeddings) < len(texts):
        start = len(all_embeddings)
        batch = texts[start:start + batch_size]

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=768
            )
        )

        batch_embeddings = [
            embedding.values for embedding in response.embeddings
        ]

        if len(batch_embeddings) != len(batch):
            raise ValueError("Embedding count mismatch!")

        all_embeddings.extend(batch_embeddings)

        # Save progress after every successful batch
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(all_embeddings, f)

        print(f"Embedded {len(all_embeddings)}/{len(texts)} chunks")

        # Stay below the free-tier per-minute limit
        if len(all_embeddings) < len(texts):
            if len(all_embeddings) % 80 == 0:
                print("Pausing for 60 seconds to respect API limits...")
                time.sleep(60)

    return all_embeddings

def generate_query_embedding(text: str):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        )
    )

    return response.embeddings[0].values

