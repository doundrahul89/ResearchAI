
def chunk_text(
    text,
    chunk_size=120,
    overlap=30
):

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk = " ".join(
            words[start:end]
        )

        chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks


def create_document_chunks(documents):

    all_chunks = []

    chunk_id = 1

    for document in documents:

        for page in document["pages"]:

            page_chunks = chunk_text(
                page["text"]
            )

            for text in page_chunks:

                all_chunks.append({

                    "chunk_id": chunk_id,

                    "document_id": page[
                        "document_id"
                    ],

                    "filename": page[
                        "filename"
                    ],

                    "page": page["page"],

                    "text": text

                })

                chunk_id += 1

    return all_chunks
