
import time
import re
import random
import hashlib
import json

import pandas as pd

from benchmark import (
    ALGORITHMS,
    prepare_indexes,
    run_retrieval
)

from reranker import load_reranker

from rag_engine import (
    generate_answer,
    get_model
)


METRICS = [

    "correctness",

    "faithfulness",

    "completeness",

    "citation_accuracy",

    "answer_relevance"

]


# ==========================================
# CITATION IDENTIFIER CHECK
# ==========================================

def check_citations(answer, sources):

    pattern = (
        r"\[(D\d+),\s*p\.\s*(\d+)\]"
    )

    citations = re.findall(
        pattern,
        answer
    )

    available_sources = {

        (
            source["document_id"],
            source["page"]
        )

        for source in sources

    }

    valid_count = 0

    invalid_citations = []

    for document_id, page in citations:

        citation = (
            document_id,
            int(page)
        )

        if citation in available_sources:

            valid_count += 1

        else:

            invalid_citations.append(

                f"[{document_id}, p. {page}]"

            )

    total = len(citations)

    return {

        "total_citations": total,

        "valid_citations": valid_count,

        "invalid_citations":
            invalid_citations,

        "citation_identifier_validity": (

            valid_count / total

            if total else None

        )

    }


# ==========================================
# GENERATE ONE EXPERIMENTAL ANSWER
# ==========================================

def generate_experimental_answer(

    item,

    algorithm,

    documents,

    chunks,

    faiss_index,

    bm25_index,

    top_k=5,

    candidate_k=20

):

    start = time.perf_counter()

    sources, retrieval_time, rerank_time = (

        run_retrieval(

            question=item["question"],

            algorithm=algorithm,

            faiss_index=faiss_index,

            bm25_index=bm25_index,

            chunks=chunks,

            top_k=top_k,

            candidate_k=candidate_k

        )

    )

    generation_start = time.perf_counter()

    answer = generate_answer(

        question=item["question"],

        results=sources,

        documents=documents,

        history=[],

        full_document=False

    )

    generation_time = (

        time.perf_counter()
        - generation_start

    )

    total_time = (

        time.perf_counter()
        - start

    )

    citation_result = check_citations(

        answer,

        sources

    )

    return {

        "question_id":
            item["question_id"],

        "question":
            item["question"],

        "reference_answer":
            item["reference_answer"],

        "relevant_chunk_ids":
            item["relevant_chunk_ids"],

        "algorithm": algorithm,

        "model": get_model(),

        "top_k": top_k,

        "candidate_k": candidate_k,

        "answer": answer,

        "sources": sources,

        "retrieval_time_seconds":
            retrieval_time,

        "rerank_time_seconds":
            rerank_time,

        "generation_time_seconds":
            generation_time,

        "total_time_seconds":
            total_time,

        **citation_result

    }


# ==========================================
# BLINDED ANSWER GENERATION
# ==========================================

def run_answer_benchmark(

    dataset,

    documents,

    chunks,

    top_k=5,

    candidate_k=20,

    seed=42,

    progress_callback=None

):

    if not dataset:

        raise ValueError(
            "Evaluation dataset is empty."
        )

    if not chunks:

        raise ValueError(
            "No document chunks available."
        )

    faiss_index, bm25_index = (

        prepare_indexes(chunks)

    )

    load_reranker()

    # Warm up retrieval before timing.

    for algorithm in ALGORITHMS:

        run_retrieval(

            dataset[0]["question"],

            algorithm,

            faiss_index,

            bm25_index,

            chunks,

            top_k,

            candidate_k

        )

    rng = random.Random(seed)

    jobs = [

        (item, algorithm)

        for item in dataset

        for algorithm in ALGORITHMS

    ]

    rng.shuffle(jobs)

    records = []

    errors = []

    for index, (item, algorithm) in enumerate(

        jobs,

        start=1

    ):

        try:

            record = generate_experimental_answer(

                item=item,

                algorithm=algorithm,

                documents=documents,

                chunks=chunks,

                faiss_index=faiss_index,

                bm25_index=bm25_index,

                top_k=top_k,

                candidate_k=candidate_k

            )

            records.append(record)

        except Exception as e:

            errors.append({

                "question_id":
                    item["question_id"],

                "algorithm": algorithm,

                "error": str(e)

            })

        if progress_callback:

            progress_callback(

                index / len(jobs)

            )

    rng.shuffle(records)

    for index, record in enumerate(

        records,

        start=1

    ):

        record["answer_id"] = (
            f"ANS{index:04d}"
        )

    return records, errors


# ==========================================
# EXPERIMENT SIGNATURE
# ==========================================

def experiment_signature(records):

    payload = json.dumps(

        records,

        sort_keys=True,

        ensure_ascii=False

    )

    return hashlib.sha256(

        payload.encode("utf-8")

    ).hexdigest()


# ==========================================
# HUMAN EVALUATION SUMMARY
# ==========================================

def summarize_answer_scores(

    records,

    ratings

):

    record_lookup = {

        record["answer_id"]: record

        for record in records

    }

    rows = []

    for rating in ratings:

        answer_id = rating["answer_id"]

        if answer_id not in record_lookup:

            continue

        record = record_lookup[answer_id]

        row = {

            "answer_id": answer_id,

            "question_id":
                record["question_id"],

            "algorithm":
                record["algorithm"],

            "evaluator":
                rating["evaluator"],

            "total_time_seconds":
                record["total_time_seconds"]

        }

        for metric in METRICS:

            row[metric] = rating[metric]

        row["overall_score"] = (

            sum(

                row[metric]

                for metric in METRICS

            ) / len(METRICS)

        )

        rows.append(row)

    if not rows:

        return pd.DataFrame(), pd.DataFrame()

    detailed = pd.DataFrame(rows)

    # Average multiple evaluators per answer.

    answer_level = detailed.groupby(

        ["answer_id", "algorithm"],

        as_index=False

    )[

        METRICS + [

            "overall_score",

            "total_time_seconds"

        ]

    ].mean()

    summary = answer_level.groupby(

        "algorithm",

        as_index=False

    ).agg({

        **{

            metric: "mean"

            for metric in METRICS

        },

        "overall_score": "mean",

        "total_time_seconds": "mean",

        "answer_id": "count"

    })

    summary = summary.rename(

        columns={

            "answer_id":
                "evaluated_answers"

        }

    )

    return detailed, summary
