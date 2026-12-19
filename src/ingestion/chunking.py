from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:

        text_chunks = splitter.split_text(document["text"])

        for chunk_index, text in enumerate(text_chunks):

            chunk = {
                "text": text,
                "metadata": {
                    **document["metadata"],
                    "chunk_id": chunk_index
                }
            }

            chunks.append(chunk)

    return chunks
