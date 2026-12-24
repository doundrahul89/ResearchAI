
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

import hashlib
import json
import io

from pdf_processor import extract_pdf

from chunking import create_document_chunks

from answer_evaluation import (

    METRICS,

    run_answer_benchmark,

    summarize_answer_scores,

    experiment_signature

)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(

    page_title="ResearchAI Answer Evaluation",

    page_icon="🧪",

    layout="wide"

)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {

    "answer_records": [],

    "answer_ratings": [],

    "answer_errors": [],

    "answer_collection": None,

    "answer_dataset_signature": None

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==========================================
# PDF PROCESSING
# ==========================================

@st.cache_data(max_entries=3)
def process_documents(file_data):

    return [

        extract_pdf(

            pdf_bytes,

            filename,

            f"D{index}"

        )

        for index, (filename, pdf_bytes)

        in enumerate(file_data, start=1)

    ]


# ==========================================
# GRAPH GENERATION
# ==========================================

def create_graph(summary, metric):

    fig, ax = plt.subplots(

        figsize=(8, 5)

    )

    bars = ax.bar(

        summary["algorithm"],

        summary[metric]

    )

    title = metric.replace(

        "_", " "

    ).title()

    ax.set_title(title)

    ax.set_ylabel(

        "Mean score (1-5)"

    )

    ax.set_ylim(0, 5.6)

    ax.grid(

        axis="y",

        alpha=0.25

    )

    ax.bar_label(

        bars,

        fmt="%.2f",

        padding=3

    )

    plt.xticks(rotation=12)

    fig.tight_layout()

    return fig


def graph_bytes(fig):

    buffer = io.BytesIO()

    fig.savefig(

        buffer,

        format="png",

        dpi=300,

        bbox_inches="tight"

    )

    return buffer.getvalue()


# ==========================================
# SCORING RUBRIC
# ==========================================

rubrics = {

    "correctness": (

        "Compare factual claims with the "
        "verified reference answer and PDF."

    ),

    "faithfulness": (

        "Check whether factual claims are "
        "supported by retrieved evidence."

    ),

    "completeness": (

        "Check whether all important "
        "parts of the question are answered."

    ),

    "citation_accuracy": (

        "Check whether citations support "
        "their associated claims. Missing "
        "required citations receive score 1."

    ),

    "answer_relevance": (

        "Check whether the response directly "
        "addresses the question."

    )

}


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧪 Answer Evaluation")

    st.caption("ResearchAI 5.0")

    uploaded_files = st.file_uploader(

        "Upload Benchmark Papers",

        type=["pdf"],

        accept_multiple_files=True

    )

    dataset_file = st.file_uploader(

        "Upload Evaluation Dataset",

        type=["json"]

    )

    st.divider()

    top_k = st.slider(

        "Top K",

        1,

        10,

        5

    )

    candidate_k = st.slider(

        "Candidate Pool",

        10,

        50,

        20,

        step=5

    )

    evaluator = st.selectbox(

        "Evaluator",

        ["Author 1", "Author 2"]

    )


# ==========================================
# MAIN HEADER
# ==========================================

st.title("🧪 ResearchAI Answer Evaluation")

st.caption(

    "Correctness, faithfulness, completeness "
    "and citation evaluation."

)


if not uploaded_files or dataset_file is None:

    st.info(

        "Upload the original benchmark PDFs "
        "and evaluation_dataset.json."

    )

    st.stop()


# ==========================================
# VALIDATE DOCUMENTS
# ==========================================

if len(uploaded_files) > 5:

    st.error("Maximum 5 PDFs allowed.")

    st.stop()


file_data = [

    (file.name, file.getvalue())

    for file in uploaded_files

]


if sum(

    len(data)

    for _, data in file_data

) > 50 * 1024 * 1024:

    st.error("Maximum combined size is 50 MB.")

    st.stop()


collection_hash = hashlib.sha256()

for filename, pdf_bytes in file_data:

    collection_hash.update(

        filename.encode("utf-8")

    )

    collection_hash.update(

        hashlib.sha256(pdf_bytes).digest()

    )


collection_id = collection_hash.hexdigest()


# ==========================================
# PREPARE DOCUMENTS AND DATASET
# ==========================================

try:

    documents = process_documents(

        file_data

    )

    chunks = create_document_chunks(

        documents

    )

    if not chunks:

        raise ValueError(

            "No readable chunks found."

        )

    chunk_signature = hashlib.sha256(

        json.dumps(

            chunks,

            sort_keys=True,

            ensure_ascii=False

        ).encode("utf-8")

    ).hexdigest()

    dataset_data = json.loads(

        dataset_file.getvalue()

    )

    if (

        dataset_data["collection_id"]
        != collection_id

        or dataset_data["chunk_signature"]
        != chunk_signature

    ):

        raise ValueError(

            "Dataset does not match the PDFs. "
            "Upload the same papers in the "
            "same order as before."

        )

    dataset = dataset_data["questions"]

    if not dataset:

        raise ValueError("Dataset is empty.")

    valid_ids = {

        chunk["chunk_id"]

        for chunk in chunks

    }

    seen_ids = set()

    for item in dataset:

        if (

            not item["question"].strip()

            or not item["reference_answer"].strip()

            or not item["relevant_chunk_ids"]

            or item["question_id"] in seen_ids

            or any(

                cid not in valid_ids

                for cid in item[
                    "relevant_chunk_ids"
                ]

            )

        ):

            raise ValueError(

                "Invalid dataset annotation."

            )

        seen_ids.add(item["question_id"])

except Exception as e:

    st.error(f"Preparation failed: {e}")

    st.stop()


dataset_signature = hashlib.sha256(

    json.dumps(

        dataset_data,

        sort_keys=True,

        ensure_ascii=False

    ).encode("utf-8")

).hexdigest()


if (

    st.session_state.answer_collection
    != collection_id

    or st.session_state.answer_dataset_signature
    != dataset_signature

):

    st.session_state.answer_collection = (

        collection_id

    )

    st.session_state.answer_dataset_signature = (

        dataset_signature

    )

    st.session_state.answer_records = []

    st.session_state.answer_ratings = []

    st.session_state.answer_errors = []


# ==========================================
# STATISTICS
# ==========================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(

    "Documents",

    len(documents)

)

col2.metric(

    "Questions",

    len(dataset)

)

col3.metric(

    "Generated Answers",

    len(st.session_state.answer_records)

)

col4.metric(

    "Human Ratings",

    len(st.session_state.answer_ratings)

)


# ==========================================
# TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([

    "Generate Answers",

    "Human Evaluation",

    "Save / Import",

    "Research Results"

])


# ==========================================
# TAB 1: GENERATE ANSWERS
# ==========================================

with tab1:

    st.subheader(

        "Controlled Answer Generation"

    )

    question_count = st.number_input(

        "Number of questions to evaluate",

        min_value=1,

        max_value=len(dataset),

        value=min(3, len(dataset)),

        step=1

    )

    selected_dataset = dataset[

        :int(question_count)

    ]

    st.metric(

        "Expected Gemini API Calls",

        int(question_count) * 3

    )

    st.warning(

        "Generating answers uses Gemini API "
        "quota. Start with three questions. "
        "Download existing results before "
        "starting a new experiment."

    )

    if st.button(

        "Generate Experimental Answers",

        use_container_width=True

    ):

        progress = st.progress(0)

        try:

            with st.spinner(

                "Generating answers using "
                "all three retrieval methods..."

            ):

                records, errors = (

                    run_answer_benchmark(

                        dataset=selected_dataset,

                        documents=documents,

                        chunks=chunks,

                        top_k=top_k,

                        candidate_k=candidate_k,

                        progress_callback=(

                            lambda value:

                            progress.progress(value)

                        )

                    )

                )

            st.session_state.answer_records = (

                records

            )

            st.session_state.answer_errors = (

                errors

            )

            st.session_state.answer_ratings = []

            st.rerun()

        except Exception as e:

            st.error(

                f"Experiment failed: {e}"

            )

    if st.session_state.answer_records:

        st.success(

            f"{len(st.session_state.answer_records)} "
            "answers generated."

        )

    if st.session_state.answer_errors:

        st.warning(

            "Some experimental requests failed. "
            "Do not treat missing answers as "
            "successful observations."

        )

        st.dataframe(

            st.session_state.answer_errors

        )


# ==========================================
# TAB 2: HUMAN EVALUATION
# ==========================================

with tab2:

    st.subheader(

        "Blinded Human Evaluation"

    )

    records = st.session_state.answer_records

    if not records:

        st.info(

            "Generate experimental answers first."

        )

    else:

        record_lookup = {

            record["answer_id"]: record

            for record in records

        }

        evaluator_ratings = {

            rating["answer_id"]: rating

            for rating

            in st.session_state.answer_ratings

            if rating["evaluator"] == evaluator

        }

        st.write(

            f"Evaluator: {evaluator}"

        )

        st.progress(

            len(evaluator_ratings)

            / len(records)

        )

        st.caption(

            f"Completed: {len(evaluator_ratings)}"
            f" / {len(records)}"

        )

        answer_id = st.selectbox(

            "Select Answer",

            options=list(record_lookup.keys()),

            format_func=lambda aid: (

                aid + (

                    " — Completed"

                    if aid in evaluator_ratings

                    else " — Pending"

                )

            )

        )

        record = record_lookup[answer_id]

        st.markdown("### Question")

        st.write(record["question"])

        st.markdown("### Verified Reference Answer")

        st.info(record["reference_answer"])

        st.markdown("### Generated Answer")

        st.markdown(record["answer"])

        with st.expander(

            "Inspect Retrieved Evidence"

        ):

            for source in record["sources"]:

                st.markdown(

                    f"**[{source['document_id']}, "
                    f"p. {source['page']}]**"

                )

                st.caption(source["filename"])

                st.write(source["text"])

                st.divider()

        with st.expander(

            "Inspect Ground-Truth Evidence"

        ):

            for chunk in chunks:

                if chunk["chunk_id"] in record[

                    "relevant_chunk_ids"

                ]:

                    st.markdown(

                        f"**Chunk {chunk['chunk_id']} "
                        f"— {chunk['document_id']}, "
                        f"Page {chunk['page']}**"

                    )

                    st.write(chunk["text"])

                    st.divider()

        existing = evaluator_ratings.get(

            answer_id,

            {}

        )

        with st.form(

            f"rating_{evaluator}_{answer_id}"

        ):

            ratings = {}

            for metric in METRICS:

                ratings[metric] = st.radio(

                    metric.replace(

                        "_", " "

                    ).title(),

                    options=[1, 2, 3, 4, 5],

                    index=(

                        existing[metric] - 1

                        if metric in existing

                        else None

                    ),

                    horizontal=True,

                    help=rubrics[metric]

                )

                st.caption(rubrics[metric])

            notes = st.text_area(

                "Evaluation Notes",

                value=existing.get(

                    "notes", ""

                )

            )

            submitted = st.form_submit_button(

                "Save Evaluation"

            )

        if submitted:

            if any(

                value is None

                for value in ratings.values()

            ):

                st.warning(

                    "Score every evaluation metric."

                )

            else:

                new_rating = {

                    "answer_id": answer_id,

                    "evaluator": evaluator,

                    **ratings,

                    "notes": notes

                }

                st.session_state.answer_ratings = [

                    rating

                    for rating

                    in st.session_state.answer_ratings

                    if not (

                        rating["answer_id"] == answer_id

                        and rating["evaluator"]
                        == evaluator

                    )

                ]

                st.session_state.answer_ratings.append(

                    new_rating

                )

                st.rerun()


# ==========================================
# TAB 3: SAVE AND IMPORT
# ==========================================

with tab3:

    st.subheader("Save Experiment Progress")

    records = st.session_state.answer_records

    if records:

        signature = experiment_signature(

            records

        )

        bundle = {

            "collection_id": collection_id,

            "dataset_signature":
                dataset_signature,

            "experiment_signature":
                signature,

            "records": records,

            "errors":
                st.session_state.answer_errors,

            "ratings":
                st.session_state.answer_ratings

        }

        st.download_button(

            "Download Complete Experiment",

            data=json.dumps(

                bundle,

                indent=4,

                ensure_ascii=False

            ),

            file_name="answer_experiment.json",

            mime="application/json"

        )

        rating_bundle = {

            "experiment_signature":
                signature,

            "ratings": [

                rating

                for rating

                in st.session_state.answer_ratings

                if rating["evaluator"] == evaluator

            ]

        }

        st.download_button(

            "Download My Ratings",

            data=json.dumps(

                rating_bundle,

                indent=4,

                ensure_ascii=False

            ),

            file_name=(

                evaluator.replace(" ", "_")

                + "_ratings.json"

            ),

            mime="application/json"

        )

    imported = st.file_uploader(

        "Restore Complete Experiment",

        type=["json"],

        key="restore_experiment"

    )

    if imported and st.button(

        "Restore Experiment"

    ):

        try:

            bundle = json.loads(

                imported.getvalue()

            )

            if (

                bundle["collection_id"]
                != collection_id

                or bundle["dataset_signature"]
                != dataset_signature

            ):

                raise ValueError(

                    "Experiment does not match "
                    "the current dataset."

                )

            if experiment_signature(

                bundle["records"]

            ) != bundle["experiment_signature"]:

                raise ValueError(

                    "Experiment signature mismatch."

                )

            st.session_state.answer_records = (

                bundle["records"]

            )

            st.session_state.answer_ratings = (

                bundle["ratings"]

            )

            st.session_state.answer_errors = (

                bundle.get("errors", [])

            )

            st.rerun()

        except Exception as e:

            st.error(f"Restore failed: {e}")

    rating_file = st.file_uploader(

        "Import Evaluator Ratings",

        type=["json"],

        key="rating_import"

    )

    if rating_file and st.button(

        "Merge Ratings"

    ):

        try:

            data = json.loads(

                rating_file.getvalue()

            )

            records = (

                st.session_state.answer_records

            )

            if not records:

                raise ValueError(

                    "Restore the experiment first."

                )

            if data["experiment_signature"] != (

                experiment_signature(records)

            ):

                raise ValueError(

                    "Ratings belong to a "
                    "different experiment."

                )

            valid_answer_ids = {

                record["answer_id"]

                for record in records

            }

            for rating in data["ratings"]:

                if (

                    rating["answer_id"]
                    not in valid_answer_ids

                    or rating["evaluator"]
                    not in ["Author 1", "Author 2"]

                    or any(

                        type(rating[metric]) is not int

                        or not 1 <= rating[metric] <= 5

                        for metric in METRICS

                    )

                ):

                    raise ValueError(

                        "Invalid rating record."

                    )

            merged = {

                (

                    rating["answer_id"],

                    rating["evaluator"]

                ): rating

                for rating

                in st.session_state.answer_ratings

            }

            for rating in data["ratings"]:

                merged[(

                    rating["answer_id"],

                    rating["evaluator"]

                )] = rating

            st.session_state.answer_ratings = (

                list(merged.values())

            )

            st.rerun()

        except Exception as e:

            st.error(f"Import failed: {e}")


# ==========================================
# TAB 4: RESEARCH RESULTS
# ==========================================

with tab4:

    st.subheader("Answer Quality Results")

    records = st.session_state.answer_records

    ratings = st.session_state.answer_ratings

    expected_ratings = len(records) * 2

    if not records or not ratings:

        st.info(

            "Generate answers and complete "
            "human evaluations first."

        )

    else:

        st.write(

            f"Ratings completed: "
            f"{len(ratings)} / {expected_ratings}"

        )

        if len(ratings) < expected_ratings:

            st.warning(

                "Complete both independent "
                "evaluations before revealing "
                "algorithm identities."

            )

        else:

            reveal = st.checkbox(

                "Both authors have finished. "
                "Reveal algorithm results."

            )

            if reveal:

                detailed, summary = (

                    summarize_answer_scores(

                        records,

                        ratings

                    )

                )

                if st.session_state.answer_errors:

                    st.warning(

                        "This experiment contains "
                        "failed requests. Resolve "
                        "missing observations before "
                        "formal comparisons."

                    )

                st.dataframe(

                    summary.round(4),

                    use_container_width=True

                )

                st.download_button(

                    "Download Detailed Ratings",

                    data=detailed.to_csv(

                        index=False

                    ),

                    file_name=(

                        "answer_quality_detailed.csv"

                    ),

                    mime="text/csv"

                )

                st.download_button(

                    "Download Answer Summary",

                    data=summary.to_csv(

                        index=False

                    ),

                    file_name=(

                        "answer_quality_summary.csv"

                    ),

                    mime="text/csv"

                )

                record_df = pd.DataFrame(records)

                st.download_button(

                    "Download Generated Answers",

                    data=record_df.to_csv(

                        index=False

                    ),

                    file_name="generated_answers.csv",

                    mime="text/csv"

                )

                for metric in METRICS + [

                    "overall_score"

                ]:

                    st.subheader(

                        metric.replace(

                            "_", " "

                        ).title()

                    )

                    fig = create_graph(

                        summary,

                        metric

                    )

                    st.pyplot(fig)

                    st.download_button(

                        f"Download {metric} Graph",

                        data=graph_bytes(fig),

                        file_name=(

                            f"{metric}_comparison.png"

                        ),

                        mime="image/png",

                        key=f"graph_{metric}"

                    )

                    plt.close(fig)
