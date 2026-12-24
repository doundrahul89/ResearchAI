
import streamlit as st

from sentence_transformers import CrossEncoder


# ==========================================
# LOAD CROSS-ENCODER MODEL
# ==========================================

@st.cache_resource
def load_reranker():

    model = CrossEncoder(

        "cross-encoder/ms-marco-MiniLM-L-6-v2",

        device="cpu",

        max_length=512

    )

    return model


# ==========================================
# RE-RANK RETRIEVED CHUNKS
# ==========================================

def rerank_results(

    question,

    results

):

    if not results:

        return []

    model = load_reranker()

    pairs = [

        (question, result["text"])

        for result in results

    ]

    scores = model.predict(

        pairs,

        batch_size=8,

        show_progress_bar=False

    )

    reranked_results = []

    for result, score in zip(

        results,

        scores

    ):

        updated_result = dict(result)

        updated_result["rerank_score"] = (
            float(score)
        )

        updated_result["score"] = (
            float(score)
        )

        reranked_results.append(
            updated_result
        )

    reranked_results.sort(

        key=lambda result:
            result["rerank_score"],

        reverse=True

    )

    return reranked_results
