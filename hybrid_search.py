
import re
import numpy as np

from rank_bm25 import BM25Okapi

from embeddings import generate_embeddings


# ==========================================
# TOKENIZATION
# ==========================================

def tokenize(text):

    return re.findall(
        r"\w+",
        text.lower()
    )


# ==========================================
# CREATE BM25 INDEX
# ==========================================

def create_bm25_index(chunks):

    tokenized_corpus = [

        tokenize(chunk["text"])

        for chunk in chunks

    ]

    if not any(tokenized_corpus):

        raise ValueError(
            "No searchable tokens found."
        )

    return BM25Okapi(
        tokenized_corpus
    )


# ==========================================
# SEMANTIC RANKING
# ==========================================

def semantic_search(
    question,
    index,
    candidate_k=20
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

    candidate_k = min(
        candidate_k,
        index.ntotal
    )

    scores, indices = index.search(

        query_embedding,

        candidate_k

    )

    return [

        (int(idx), float(score))

        for idx, score in zip(
            indices[0],
            scores[0]
        )

        if idx >= 0

    ]


# ==========================================
# BM25 KEYWORD RANKING
# ==========================================

def keyword_search(
    question,
    bm25_index,
    candidate_k=20
):

    query_tokens = tokenize(
        question
    )

    if not query_tokens:

        return []

    scores = bm25_index.get_scores(
        query_tokens
    )

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    query_terms = set(query_tokens)

    results = []

    for idx in ranked_indices:

        document_terms = set(
            bm25_index.doc_freqs[int(idx)]
        )

        if not query_terms.intersection(
            document_terms
        ):

            continue

        results.append(

            (int(idx), float(scores[idx]))

        )

        if len(results) >= candidate_k:

            break

    return results


# ==========================================
# RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(

    semantic_results,

    keyword_results,

    rrf_k=60

):

    fused_scores = {}

    for ranking in [

        semantic_results,

        keyword_results

    ]:

        for rank, (idx, _) in enumerate(

            ranking,

            start=1

        ):

            fused_scores[idx] = (

                fused_scores.get(idx, 0.0)

                + 1.0 / (rrf_k + rank)

            )

    return sorted(

        fused_scores.items(),

        key=lambda item: (
            -item[1],
            item[0]
        )

    )


# ==========================================
# HYBRID RETRIEVAL
# ==========================================

def hybrid_search(

    question,

    index,

    bm25_index,

    chunks,

    candidate_k=20,

    rrf_k=60

):

    semantic_results = semantic_search(

        question,

        index,

        candidate_k

    )

    keyword_results = keyword_search(

        question,

        bm25_index,

        candidate_k

    )

    fused_results = reciprocal_rank_fusion(

        semantic_results,

        keyword_results,

        rrf_k

    )

    semantic_scores = dict(
        semantic_results
    )

    keyword_scores = dict(
        keyword_results
    )

    results = []

    for idx, fused_score in fused_results:

        result = dict(
            chunks[idx]
        )

        result["semantic_score"] = (
            semantic_scores.get(idx)
        )

        result["bm25_score"] = (
            keyword_scores.get(idx)
        )

        result["rrf_score"] = float(
            fused_score
        )

        result["score"] = float(
            fused_score
        )

        results.append(result)

    return results


# ==========================================
# SELECT FINAL RESULTS
# ==========================================

def select_results(

    results,

    top_k=5,

    balanced=False

):

    if not balanced:

        return results[:top_k]

    selected = []

    document_counts = {}

    for result in results:

        document_id = result["document_id"]

        count = document_counts.get(
            document_id,
            0
        )

        if count >= top_k:

            continue

        selected.append(result)

        document_counts[document_id] = (
            count + 1
        )

    return selected
