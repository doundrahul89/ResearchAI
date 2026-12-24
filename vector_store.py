
import faiss
import numpy as np

from embeddings import generate_embeddings


def create_index(embeddings):

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return index


def search_index(
    question,
    index,
    chunks,
    top_k=5,
    balanced=False
):

    if index.ntotal == 0:
        return []

    query_embedding = generate_embeddings(
        [question]
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    search_count = (
        index.ntotal
        if balanced
        else min(top_k, index.ntotal)
    )

    scores, indices = index.search(
        query_embedding,
        search_count
    )

    results = []

    document_counts = {}

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        document_id = chunk["document_id"]

        if balanced:

            count = document_counts.get(
                document_id,
                0
            )

            if count >= top_k:
                continue

            document_counts[document_id] = (
                count + 1
            )

        result = dict(chunk)

        result["score"] = float(score)

        results.append(result)

    return results
