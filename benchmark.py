
import time
import statistics
import pandas as pd

from vector_store import (
    create_index,
    search_index
)

from hybrid_search import (
    create_bm25_index,
    hybrid_search,
    select_results
)

from reranker import (
    rerank_results,
    load_reranker
)

from embeddings import generate_embeddings

from evaluation import evaluate_retrieval


ALGORITHMS = [

    "A - FAISS",

    "B - Hybrid",

    "C - Hybrid + Reranking"

]


def prepare_indexes(chunks):

    texts = [

        chunk["text"]

        for chunk in chunks

    ]

    embeddings = generate_embeddings(
        texts
    )

    faiss_index = create_index(
        embeddings
    )

    bm25_index = create_bm25_index(
        chunks
    )

    return faiss_index, bm25_index


def run_retrieval(

    question,

    algorithm,

    faiss_index,

    bm25_index,

    chunks,

    top_k=5,

    candidate_k=20

):

    start = time.perf_counter()

    rerank_time = 0.0

    if algorithm == "A - FAISS":

        results = search_index(

            question=question,

            index=faiss_index,

            chunks=chunks,

            top_k=top_k,

            balanced=False

        )

    else:

        results = hybrid_search(

            question=question,

            index=faiss_index,

            bm25_index=bm25_index,

            chunks=chunks,

            candidate_k=candidate_k

        )

        results = results[:candidate_k]

        if algorithm == "C - Hybrid + Reranking":

            rerank_start = time.perf_counter()

            results = rerank_results(

                question,

                results

            )

            rerank_time = (

                time.perf_counter()
                - rerank_start

            )

        results = select_results(

            results,

            top_k=top_k,

            balanced=False

        )

    latency = time.perf_counter() - start

    return results, latency, rerank_time


def run_benchmark(

    dataset,

    chunks,

    top_k=5,

    candidate_k=20,

    repeats=3,

    progress_callback=None

):

    if not dataset or not chunks:

        raise ValueError(
            "Dataset and document chunks "
            "are required."
        )

    if repeats < 1:

        raise ValueError(
            "At least one repeat is required."
        )

    faiss_index, bm25_index = (
        prepare_indexes(chunks)
    )

    # Load model before timing.

    load_reranker()

    # Warm up all three retrieval methods.

    warmup_question = dataset[0]["question"]

    for algorithm in ALGORITHMS:

        run_retrieval(

            warmup_question,

            algorithm,

            faiss_index,

            bm25_index,

            chunks,

            top_k,

            candidate_k

        )

    rows = []

    total_steps = len(dataset) * len(ALGORITHMS)

    completed = 0

    for item in dataset:

        question = item["question"]

        relevant_ids = item[
            "relevant_chunk_ids"
        ]

        for algorithm in ALGORITHMS:

            latencies = []

            rerank_times = []

            results = []

            for _ in range(repeats):

                results, latency, rerank_time = (
                    run_retrieval(

                        question,

                        algorithm,

                        faiss_index,

                        bm25_index,

                        chunks,

                        top_k,

                        candidate_k

                    )
                )

                latencies.append(latency)

                rerank_times.append(
                    rerank_time
                )

            retrieved_ids = [

                result["chunk_id"]

                for result in results

            ]

            metrics = evaluate_retrieval(

                retrieved_ids,

                relevant_ids,

                top_k

            )

            rows.append({

                "question_id": item[
                    "question_id"
                ],

                "question": question,

                "algorithm": algorithm,

                "top_k": top_k,

                "candidate_k": candidate_k,

                "repeats": repeats,

                "precision": metrics[
                    "precision"
                ],

                "recall": metrics[
                    "recall"
                ],

                "f1": metrics["f1"],

                "reciprocal_rank": metrics[
                    "reciprocal_rank"
                ],

                "hit_rate": metrics[
                    "hit_rate"
                ],

                "latency_seconds": (
                    statistics.median(latencies)
                ),

                "rerank_seconds": (
                    statistics.median(rerank_times)
                ),

                "retrieved_chunk_ids": ";".join(

                    str(i)

                    for i in retrieved_ids

                ),

                "relevant_chunk_ids": ";".join(

                    str(i)

                    for i in relevant_ids

                )

            })

            completed += 1

            if progress_callback:

                progress_callback(

                    completed / total_steps

                )

    return pd.DataFrame(rows)


def summarize_results(results):

    summary = results.groupby(

        "algorithm",

        sort=False

    ).agg({

        "precision": "mean",

        "recall": "mean",

        "f1": "mean",

        "reciprocal_rank": "mean",

        "hit_rate": "mean",

        "latency_seconds": "mean",

        "rerank_seconds": "mean"

    }).reset_index()

    summary = summary.rename(

        columns={

            "reciprocal_rank": "MRR",

            "latency_seconds":
                "mean_retrieval_latency",

            "rerank_seconds":
                "mean_rerank_latency"

        }

    )

    return summary
