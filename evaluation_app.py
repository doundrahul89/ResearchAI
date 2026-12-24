
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import hashlib
import json
import io

from pdf_processor import extract_pdf

from chunking import create_document_chunks

from benchmark import (
    run_benchmark,
    summarize_results
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(

    page_title="ResearchAI Evaluation Lab",

    page_icon="📊",

    layout="wide"

)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {

    "evaluation_dataset": [],

    "benchmark_results": None,

    "evaluation_collection": None

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==========================================
# PDF PROCESSING
# ==========================================

@st.cache_data(max_entries=3)
def process_papers(file_data):

    documents = []

    for i, (filename, pdf_bytes) in enumerate(

        file_data,

        start=1

    ):

        documents.append(

            extract_pdf(

                pdf_bytes,

                filename,

                f"D{i}"

            )

        )

    return documents


# ==========================================
# GRAPH GENERATION
# ==========================================

def create_graph(summary, metric, title):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    values = summary[metric]

    bars = ax.bar(

        summary["algorithm"],

        values

    )

    ax.set_title(title)

    ax.set_ylabel(metric)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    if metric in [

        "precision",

        "recall",

        "f1",

        "MRR",

        "hit_rate"

    ]:

        ax.set_ylim(0, 1.12)

    ax.bar_label(

        bars,

        fmt="%.3f",

        padding=3

    )

    plt.xticks(
        rotation=12
    )

    fig.tight_layout()

    return fig


def graph_to_bytes(fig):

    buffer = io.BytesIO()

    fig.savefig(

        buffer,

        format="png",

        dpi=300,

        bbox_inches="tight"

    )

    return buffer.getvalue()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📊 Evaluation Lab")

    st.caption(
        "ResearchAI 5.0"
    )

    uploaded_files = st.file_uploader(

        "Upload Benchmark Papers",

        type=["pdf"],

        accept_multiple_files=True

    )

    st.divider()

    st.subheader("Experiment Settings")

    top_k = st.slider(

        "Top K",

        min_value=1,

        max_value=10,

        value=5

    )

    candidate_k = st.slider(

        "Candidate Pool",

        min_value=10,

        max_value=50,

        value=20,

        step=5

    )

    repeats = st.slider(

        "Timing Repetitions",

        min_value=1,

        max_value=5,

        value=3

    )

    st.caption(

        "Each retrieval configuration is "
        "repeated to reduce timing noise."

    )


# ==========================================
# MAIN HEADER
# ==========================================

st.title("📊 ResearchAI Evaluation Lab")

st.caption(

    "Controlled evaluation of semantic, "
    "hybrid and re-ranked retrieval."

)

if not uploaded_files:

    st.info(
        "Upload research papers to begin."
    )

    st.stop()


# ==========================================
# VALIDATE UPLOADS
# ==========================================

if len(uploaded_files) > 5:

    st.error(
        "Upload a maximum of 5 papers."
    )

    st.stop()


file_data = [

    (file.name, file.getvalue())

    for file in uploaded_files

]

if sum(
    len(data)
    for _, data in file_data
) > 50 * 1024 * 1024:

    st.error(
        "Combined upload limit is 50 MB."
    )

    st.stop()


# ==========================================
# IDENTIFY DATASET COLLECTION
# ==========================================

collection_hash = hashlib.sha256()

for filename, pdf_bytes in file_data:

    collection_hash.update(
        filename.encode("utf-8")
    )

    collection_hash.update(
        hashlib.sha256(pdf_bytes).digest()
    )

collection_id = collection_hash.hexdigest()


if (

    st.session_state.evaluation_collection

    != collection_id

):

    st.session_state.evaluation_collection = (
        collection_id
    )

    st.session_state.evaluation_dataset = []

    st.session_state.benchmark_results = None


# ==========================================
# PROCESS DOCUMENTS
# ==========================================

try:

    with st.spinner(
        "Preparing benchmark documents..."
    ):

        documents = process_papers(
            file_data
        )

        chunks = create_document_chunks(
            documents
        )

except Exception as e:

    st.error(
        f"Document processing failed: {e}"
    )

    st.stop()


if not chunks:

    st.error(
        "No readable chunks found."
    )

    st.stop()


chunk_lookup = {

    chunk["chunk_id"]: chunk

    for chunk in chunks

}


# Identify the exact chunk collection.

chunk_signature = hashlib.sha256(

    json.dumps(

        chunks,

        sort_keys=True,

        ensure_ascii=False

    ).encode("utf-8")

).hexdigest()


# ==========================================
# STATISTICS
# ==========================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Documents",
    len(documents)
)

col2.metric(
    "Available Chunks",
    len(chunks)
)

col3.metric(

    "Annotated Questions",

    len(
        st.session_state.evaluation_dataset
    )

)


# ==========================================
# TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([

    "📚 Chunk Explorer",

    "📝 Ground Truth",

    "🧪 Benchmark",

    "📈 Results"

])


# ==========================================
# TAB 1: CHUNK EXPLORER
# ==========================================

with tab1:

    st.subheader(
        "Inspect Research Evidence"
    )

    search_text = st.text_input(

        "Search chunks by keyword"

    )

    selected_document = st.selectbox(

        "Filter by document",

        ["All Documents"] + [

            doc["document_id"]

            for doc in documents

        ]

    )

    filtered_chunks = [

        chunk

        for chunk in chunks

        if (

            selected_document == "All Documents"

            or chunk["document_id"]
            == selected_document

        )

        and (

            not search_text

            or search_text.lower()
            in chunk["text"].lower()

        )

    ]

    st.write(

        f"Matching chunks: "
        f"{len(filtered_chunks)}"

    )

    for chunk in filtered_chunks:

        with st.expander(

            f"Chunk {chunk['chunk_id']} — "

            f"{chunk['document_id']} — "

            f"Page {chunk['page']}"

        ):

            st.caption(
                chunk["filename"]
            )

            st.write(
                chunk["text"]
            )

    chunk_df = pd.DataFrame(chunks)

    st.download_button(

        "Download Chunk Collection",

        data=chunk_df.to_csv(index=False),

        file_name="research_chunks.csv",

        mime="text/csv"

    )


# ==========================================
# TAB 2: GROUND TRUTH ANNOTATION
# ==========================================

with tab2:

    st.subheader(
        "Create Evaluation Dataset"
    )

    st.info(

        "Read the original papers and identify "
        "all chunks that contain evidence "
        "relevant to each question."

    )

    with st.form(
        "annotation_form",
        clear_on_submit=True
    ):

        question = st.text_area(

            "Evaluation Question"

        )

        reference_answer = st.text_area(

            "Verified Reference Answer"

        )

        relevant_ids = st.multiselect(

            "Relevant Chunk IDs",

            options=list(
                chunk_lookup.keys()
            ),

            format_func=lambda cid: (

                f"Chunk {cid} | "

                f"{chunk_lookup[cid]['document_id']} "

                f"Page {chunk_lookup[cid]['page']}"

            )

        )

        submitted = st.form_submit_button(

            "Add Evaluation Question"

        )

    if submitted:

        if (

            not question.strip()

            or not reference_answer.strip()

            or not relevant_ids

        ):

            st.warning(

                "Enter a question, verified "
                "reference answer and relevant chunks."

            )

        else:

            dataset = (
                st.session_state.evaluation_dataset
            )

            dataset.append({

                "question_id": f"Q{len(dataset)+1:03d}",

                "question": question.strip(),

                "reference_answer":
                    reference_answer.strip(),

                "relevant_chunk_ids":
                    sorted(set(relevant_ids))

            })

            st.session_state.benchmark_results = None

            st.rerun()


    if st.session_state.evaluation_dataset:

        st.dataframe(

            st.session_state.evaluation_dataset,

            use_container_width=True

        )

        dataset_export = {

            "collection_id": collection_id,

            "chunk_signature": chunk_signature,

            "questions":
                st.session_state.evaluation_dataset

        }

        st.download_button(

            "Download Evaluation Dataset",

            data=json.dumps(

                dataset_export,

                indent=4,

                ensure_ascii=False

            ),

            file_name="evaluation_dataset.json",

            mime="application/json"

        )

        if st.button(
            "Clear Evaluation Dataset"
        ):

            st.session_state.evaluation_dataset = []

            st.session_state.benchmark_results = None

            st.rerun()


    st.divider()

    imported_dataset = st.file_uploader(

        "Import Saved Evaluation Dataset",

        type=["json"],

        key="dataset_import"

    )

    if imported_dataset is not None:

        if st.button(
            "Load Dataset"
        ):

            try:

                data = json.loads(

                    imported_dataset.getvalue()

                )

                if (

                    data["collection_id"]
                    != collection_id

                    or data["chunk_signature"]
                    != chunk_signature

                ):

                    raise ValueError(

                        "Dataset does not match "
                        "the current document chunks."

                    )

                questions = data["questions"]

                if not isinstance(
                    questions,
                    list
                ) or not questions:

                    raise ValueError(
                        "Invalid question dataset."
                    )

                seen_ids = set()

                for item in questions:

                    ids = item[
                        "relevant_chunk_ids"
                    ]

                    if (

                        not item["question"].strip()

                        or not item[
                            "reference_answer"
                        ].strip()

                        or not ids

                        or any(

                            cid not in chunk_lookup

                            for cid in ids

                        )

                        or item["question_id"]
                        in seen_ids

                    ):

                        raise ValueError(

                            "Invalid question or "
                            "relevance annotation."

                        )

                    seen_ids.add(
                        item["question_id"]
                    )

                st.session_state.evaluation_dataset = (
                    questions
                )

                st.session_state.benchmark_results = None

                st.rerun()

            except Exception as e:

                st.error(
                    f"Dataset import failed: {e}"
                )


# ==========================================
# TAB 3: AUTOMATED BENCHMARK
# ==========================================

with tab3:

    st.subheader(
        "Run Controlled Experiments"
    )

    st.write(
        "A — FAISS Semantic Retrieval"
    )

    st.write(
        "B — Hybrid FAISS + BM25"
    )

    st.write(
        "C — Hybrid + Cross-Encoder"
    )

    question_count = len(

        st.session_state.evaluation_dataset

    )

    st.metric(

        "Total Timed Retrieval Runs",

        question_count * 3 * repeats

    )

    if st.button(

        "🚀 Run Benchmark",

        disabled=question_count == 0,

        use_container_width=True

    ):

        progress_bar = st.progress(0)

        try:

            with st.spinner(
                "Running retrieval experiments..."
            ):

                results = run_benchmark(

                    dataset=(
                        st.session_state
                        .evaluation_dataset
                    ),

                    chunks=chunks,

                    top_k=top_k,

                    candidate_k=candidate_k,

                    repeats=repeats,

                    progress_callback=(
                        lambda value:
                        progress_bar.progress(value)
                    )

                )

                st.session_state.benchmark_results = (
                    results
                )

            st.success(

                "Benchmark completed successfully."

            )

        except Exception as e:

            st.error(
                f"Benchmark failed: {e}"
            )


# ==========================================
# TAB 4: RESULTS AND GRAPHS
# ==========================================

with tab4:

    st.subheader(
        "Experimental Results"
    )

    results = (
        st.session_state.benchmark_results
    )

    if results is None:

        st.info(

            "Run the benchmark to generate "
            "experimental results."

        )

    else:

        summary = summarize_results(
            results
        )

        st.dataframe(

            summary.round(4),

            use_container_width=True

        )

        st.download_button(

            "Download Detailed Results CSV",

            data=results.to_csv(index=False),

            file_name="benchmark_results.csv",

            mime="text/csv"

        )

        st.download_button(

            "Download Summary CSV",

            data=summary.to_csv(index=False),

            file_name="benchmark_summary.csv",

            mime="text/csv"

        )

        st.divider()

        metrics = [

            ("precision", "Precision Comparison"),

            ("recall", "Recall Comparison"),

            ("f1", "F1-Score Comparison"),

            ("MRR", "Mean Reciprocal Rank"),

            ("hit_rate", "Hit Rate Comparison"),

            (
                "mean_retrieval_latency",
                "Retrieval Latency (Seconds)"
            ),

            (
                "mean_rerank_latency",
                "Re-ranking Latency (Seconds)"
            )

        ]

        for metric, title in metrics:

            st.subheader(title)

            fig = create_graph(

                summary,

                metric,

                title

            )

            st.pyplot(fig)

            st.download_button(

                f"Download {title}",

                data=graph_to_bytes(fig),

                file_name=f"{metric}_comparison.png",

                mime="image/png",

                key=f"download_{metric}"

            )

            plt.close(fig)
