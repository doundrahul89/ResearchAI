
import streamlit as st
import hashlib
import time
import csv
import io

from pdf_processor import extract_pdf

from chunking import create_document_chunks

from embeddings import generate_embeddings

from vector_store import (
    create_index,
    search_index
)

from hybrid_search import (
    create_bm25_index,
    hybrid_search,
    select_results
)

from reranker import rerank_results

from rag_engine import (
    generate_answer,
    rewrite_question,
    is_summary_question,
    is_comparison_question
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(

    page_title="ResearchAI 4.0",

    page_icon="📚",

    layout="wide",

    initial_sidebar_state="expanded"

)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

[data-testid="stChatMessage"] {
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 12px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {

    "messages": [],

    "collection_id": None,

    "active_scope": None,

    "experiment_logs": []

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==========================================
# CACHED PROCESSING
# ==========================================

@st.cache_data(max_entries=5)
def process_documents(file_data):

    documents = []

    for i, (filename, pdf_bytes) in enumerate(

        file_data,

        start=1

    ):

        document = extract_pdf(

            pdf_bytes=pdf_bytes,

            filename=filename,

            document_id=f"D{i}"

        )

        documents.append(document)

    return documents


@st.cache_data(max_entries=5)
def embed_chunks(text_chunks):

    return generate_embeddings(
        text_chunks
    )


@st.cache_resource(max_entries=5)
def build_indexes(chunks, embeddings):

    faiss_index = create_index(
        embeddings
    )

    bm25_index = create_bm25_index(
        chunks
    )

    return faiss_index, bm25_index


# ==========================================
# CSV EXPORT
# ==========================================

def export_experiment_logs(logs):

    if not logs:

        return ""

    output = io.StringIO()

    writer = csv.DictWriter(

        output,

        fieldnames=list(
            logs[0].keys()
        )

    )

    writer.writeheader()

    writer.writerows(logs)

    return output.getvalue()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📚 ResearchAI")

    st.caption(
        "Advanced Hybrid RAG Assistant"
    )

    st.divider()

    if st.button(

        "➕ New Chat",

        use_container_width=True

    ):

        st.session_state.messages = []

        st.rerun()

    st.subheader("📂 Research Library")

    uploaded_files = st.file_uploader(

        "Upload Research Papers",

        type=["pdf"],

        accept_multiple_files=True

    )

    st.caption(
        "Maximum 5 PDFs, 50 MB combined."
    )

    st.divider()

    st.subheader("⚙️ Retrieval Settings")

    retrieval_mode = st.selectbox(

        "Retrieval Algorithm",

        [

            "A - FAISS Semantic Search",

            "B - Hybrid FAISS + BM25",

            "C - Hybrid + Re-ranking"

        ],

        index=2

    )

    top_k = st.slider(

        "Final Retrieved Chunks",

        min_value=1,

        max_value=10,

        value=5

    )

    candidate_k = st.slider(

        "Candidate Pool Size",

        min_value=10,

        max_value=50,

        value=20,

        step=5

    )

    st.caption(
        "Hybrid search retrieves candidates "
        "from each search algorithm."
    )

    st.divider()

    st.subheader("🧪 Experiment Settings")

    experiment_mode = st.checkbox(

        "Controlled Experiment Mode",

        value=False

    )

    if experiment_mode:

        st.info(

            "Disables conversation-based query "
            "rewriting and full-document summary "
            "routing for fairer retrieval comparisons."

        )


# ==========================================
# MAIN HEADER
# ==========================================

st.title("📚 ResearchAI 4.0")

st.caption(

    "AI-Based Research Paper Question-Answering "
    "Assistant Using Retrieval-Augmented Generation"

)

st.divider()


# ==========================================
# WELCOME SCREEN
# ==========================================

if not uploaded_files:

    st.session_state.messages = []

    st.session_state.collection_id = None

    st.session_state.active_scope = None

    st.info(

        "Upload research papers to begin "
        "advanced hybrid retrieval."

    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 🧠 Semantic Search")

        st.write(
            "Meaning-based FAISS retrieval."
        )

    with col2:

        st.markdown("### 🔍 Keyword Search")

        st.write(
            "BM25 technical term matching."
        )

    with col3:

        st.markdown("### 🎯 Re-ranking")

        st.write(
            "Cross-Encoder evidence ranking."
        )

    st.stop()


# ==========================================
# UPLOAD VALIDATION
# ==========================================

if len(uploaded_files) > 5:

    st.warning(
        "Upload a maximum of 5 PDFs."
    )

    st.stop()


file_data = [

    (file.name, file.getvalue())

    for file in uploaded_files

]


total_bytes = sum(

    len(data)

    for _, data in file_data

)


if total_bytes > 50 * 1024 * 1024:

    st.warning(
        "Combined PDF size exceeds 50 MB."
    )

    st.stop()


# ==========================================
# COLLECTION IDENTIFICATION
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
    st.session_state.collection_id
    != collection_id
):

    st.session_state.messages = []

    st.session_state.collection_id = (
        collection_id
    )

    st.session_state.active_scope = None


# ==========================================
# PROCESS DOCUMENTS
# ==========================================

try:

    with st.spinner(
        "Processing research papers..."
    ):

        documents = process_documents(
            file_data
        )

except Exception as e:

    st.error(
        f"PDF processing failed: {e}"
    )

    st.stop()


valid_documents = []

for document in documents:

    if document["pages"]:

        valid_documents.append(document)

    else:

        st.warning(

            f"No readable text found in "
            f"{document['filename']}."

        )


if not valid_documents:

    st.error(
        "No readable PDF documents found."
    )

    st.stop()


# ==========================================
# ACTIVE DOCUMENT SELECTION
# ==========================================

document_labels = {

    document["document_id"]:

    f"{document['document_id']} — "
    f"{document['filename']}"

    for document in valid_documents

}


with st.sidebar:

    st.divider()

    st.subheader("📑 Active Documents")

    selected_ids = st.multiselect(

        "Select papers to analyze",

        options=list(
            document_labels.keys()
        ),

        default=list(
            document_labels.keys()
        ),

        format_func=lambda doc_id:
            document_labels[doc_id],

        key=f"scope_{collection_id}"

    )


if not selected_ids:

    st.warning(
        "Select at least one research paper."
    )

    st.stop()


active_documents = [

    document

    for document in valid_documents

    if document["document_id"]
    in selected_ids

]


active_scope = tuple(
    sorted(selected_ids)
)


if (
    st.session_state.active_scope
    != active_scope
):

    st.session_state.messages = []

    st.session_state.active_scope = (
        active_scope
    )


# ==========================================
# BUILD KNOWLEDGE BASE
# ==========================================

try:

    with st.spinner(
        "Building FAISS and BM25 indexes..."
    ):

        chunks = create_document_chunks(
            active_documents
        )

        if not chunks:

            st.error(
                "No text chunks were generated."
            )

            st.stop()

        text_chunks = [

            chunk["text"]

            for chunk in chunks

        ]

        embeddings = embed_chunks(
            text_chunks
        )

        index, bm25_index = build_indexes(

            chunks,

            embeddings

        )

except Exception as e:

    st.error(
        f"Index creation failed: {e}"
    )

    st.stop()


# ==========================================
# SIDEBAR DOWNLOADS
# ==========================================

with st.sidebar:

    st.divider()

    st.subheader("💬 Conversation")

    st.write(

        f"Messages: "
        f"{len(st.session_state.messages)}"

    )

    if st.session_state.messages:

        conversation = "\n\n".join(

            f"{msg['role'].upper()}:\n"
            f"{msg['content']}"

            for msg in st.session_state.messages

        )

        st.download_button(

            "⬇️ Download Chat",

            data=conversation,

            file_name="ResearchAI_Chat.txt",

            mime="text/plain",

            use_container_width=True

        )

    st.divider()

    st.subheader("📊 Experiment Logs")

    st.write(

        f"Recorded queries: "
        f"{len(st.session_state.experiment_logs)}"

    )

    if st.session_state.experiment_logs:

        st.download_button(

            "⬇️ Export Results CSV",

            data=export_experiment_logs(

                st.session_state.experiment_logs

            ),

            file_name="ResearchAI_Experiments.csv",

            mime="text/csv",

            use_container_width=True

        )

        if st.button(

            "Clear Experiment Logs",

            use_container_width=True

        ):

            st.session_state.experiment_logs = []

            st.rerun()

    st.divider()

    st.caption("ResearchAI v4.0")

    st.caption(
        "FAISS | BM25 | RRF | Cross-Encoder | Gemini"
    )


# ==========================================
# DOCUMENT STATISTICS
# ==========================================

total_pages = sum(

    doc["total_pages"]

    for doc in active_documents

)

total_words = sum(

    doc["total_words"]

    for doc in active_documents

)


st.success(

    f"{len(active_documents)} research "
    f"document(s) ready."

)


col1, col2, col3, col4 = st.columns(4)

col1.metric(

    "Documents",

    len(active_documents)

)

col2.metric(

    "Pages",

    total_pages

)

col3.metric(

    "Words",

    f"{total_words:,}"

)

col4.metric(

    "Chunks",

    len(chunks)

)


st.caption(

    f"Active retrieval mode: {retrieval_mode}"

)


# ==========================================
# DOCUMENT LIBRARY
# ==========================================

with st.expander("📚 Research Library"):

    for document in active_documents:

        st.markdown(

            f"**{document['document_id']} — "
            f"{document['filename']}**"

        )

        st.caption(

            f"Pages: {document['total_pages']}"

            f" | Readable pages: "
            f"{len(document['pages'])}"

            f" | Words: "
            f"{document['total_words']:,}"

        )

        preview = "\n\n".join(

            f"--- PDF Page {page['page']} ---\n"
            f"{page['text']}"

            for page in document["pages"]

        )

        st.text_area(

            "Extracted PDF Text",

            value=preview,

            height=180,

            disabled=True,

            key=(

                f"preview_{collection_id}_"
                f"{document['document_id']}"

            )

        )

        st.divider()


# ==========================================
# EXPERIMENT LOG PREVIEW
# ==========================================

if st.session_state.experiment_logs:

    with st.expander(
        "📊 View Experiment Logs"
    ):

        st.dataframe(

            st.session_state.experiment_logs,

            use_container_width=True

        )


st.divider()


# ==========================================
# DISPLAY CHAT MESSAGES
# ==========================================

def display_message(message):

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if message["role"] != "assistant":

            return

        if message.get("error"):

            return

        st.caption(

            f"Mode: "
            f"{message.get('mode', 'Unknown')}"

        )

        if "response_time" in message:

            col1, col2, col3 = st.columns(3)

            col1.metric(

                "Retrieval",

                f"{message['retrieval_time']:.2f}s"

            )

            col2.metric(

                "Re-ranking",

                f"{message['rerank_time']:.2f}s"

            )

            col3.metric(

                "Total Response",

                f"{message['response_time']:.2f}s"

            )

        if message.get("search_question"):

            with st.expander(
                "🔍 View Search Query"
            ):

                st.write(
                    message["search_question"]
                )

        if message.get("sources"):

            with st.expander(
                "📚 View Retrieved Evidence"
            ):

                for source in message["sources"]:

                    st.markdown(

                        f"**[{source['document_id']}, "
                        f"p. {source['page']}]**"

                    )

                    st.caption(
                        source["filename"]
                    )

                    st.write(
                        source["text"]
                    )

                    scores = [

                        f"Chunk: "
                        f"{source['chunk_id']}"

                    ]

                    for key, label in [

                        ("semantic_score", "FAISS"),

                        ("bm25_score", "BM25"),

                        ("rrf_score", "RRF"),

                        ("rerank_score", "Re-rank")

                    ]:

                        value = source.get(key)

                        if value is not None:

                            scores.append(

                                f"{label}: {value:.4f}"

                            )

                    st.caption(
                        " | ".join(scores)
                    )

                    st.divider()

        elif message.get("full_document"):

            st.caption(

                "Full extracted document text "
                "was selected for analysis."

            )


# ==========================================
# CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    display_message(message)


# ==========================================
# SUGGESTED QUESTIONS
# ==========================================

suggested_question = None


if not st.session_state.messages:

    st.subheader(
        "Explore your research library"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(

            "📝 Summarize Papers",

            use_container_width=True

        ):

            suggested_question = (

                "Summarize each selected "
                "research paper separately."

            )

        if st.button(

            "🔬 Compare Methodologies",

            use_container_width=True,

            disabled=len(active_documents) < 2

        ):

            suggested_question = (

                "Compare the methodologies "
                "of the selected research papers."

            )

        if st.button(

            "🎯 Research Objectives",

            use_container_width=True

        ):

            suggested_question = (

                "What are the main research "
                "objectives of each paper?"

            )

    with col2:

        if st.button(

            "📊 Research Findings",

            use_container_width=True

        ):

            suggested_question = (

                "What are the main experimental "
                "results and findings?"

            )

        if st.button(

            "📚 Literature Review",

            use_container_width=True

        ):

            suggested_question = (

                "Prepare a literature review "
                "of the selected research papers."

            )

        if st.button(

            "💡 Identify Research Gaps",

            use_container_width=True

        ):

            suggested_question = (

                "Identify documented and inferred "
                "research gaps in these papers."

            )


# ==========================================
# CHAT INPUT
# ==========================================

user_input = st.chat_input(

    "Ask questions about your research papers..."

)

question = user_input or suggested_question


# ==========================================
# ADVANCED RAG PIPELINE
# ==========================================

if question and question.strip():

    question = question.strip()

    history = [

        {

            "role": msg["role"],

            "content": msg["content"]

        }

        for msg in st.session_state.messages

        if not msg.get("error")

    ][-6:]


    if experiment_mode:

        history = []


    user_message = {

        "role": "user",

        "content": question

    }

    st.session_state.messages.append(
        user_message
    )

    display_message(user_message)


    total_start = time.perf_counter()

    rewrite_time = 0.0

    retrieval_time = 0.0

    rerank_time = 0.0

    generation_time = 0.0

    results = []

    search_question = question

    full_document = False


    try:

        # ==================================
        # QUESTION REWRITING
        # ==================================

        if history:

            rewrite_start = time.perf_counter()

            with st.spinner(
                "Understanding your question..."
            ):

                search_question = rewrite_question(

                    question,

                    history

                )

            rewrite_time = (

                time.perf_counter()
                - rewrite_start

            )


        # ==================================
        # QUESTION CLASSIFICATION
        # ==================================

        full_document = (

            not experiment_mode

            and (

                is_summary_question(question)

                or is_summary_question(
                    search_question
                )

            )

        )


        comparison_mode = (

            not experiment_mode

            and (

                is_comparison_question(question)

                or is_comparison_question(
                    search_question
                )

            )

        )


        # ==================================
        # FULL DOCUMENT ANALYSIS
        # ==================================

        if full_document:

            mode = "Full Document Analysis"


        # ==================================
        # RETRIEVAL ALGORITHMS
        # ==================================

        else:

            mode = retrieval_mode

            retrieval_start = time.perf_counter()


            with st.spinner(
                "Retrieving research evidence..."
            ):

                # MODE A: FAISS BASELINE

                if retrieval_mode.startswith("A"):

                    results = search_index(

                        question=search_question,

                        index=index,

                        chunks=chunks,

                        top_k=top_k,

                        balanced=comparison_mode

                    )

                    for result in results:

                        result["semantic_score"] = (

                            result["score"]

                        )


                # MODE B AND C: HYBRID SEARCH

                else:

                    if comparison_mode:

                        candidates = []

                        for document in active_documents:

                            doc_id = document[
                                "document_id"
                            ]

                            positions = [

                                i

                                for i, chunk in enumerate(
                                    chunks
                                )

                                if chunk["document_id"]
                                == doc_id

                            ]

                            doc_chunks = [

                                chunks[i]

                                for i in positions

                            ]

                            doc_embeddings = (
                                embeddings[positions]
                            )

                            doc_index, doc_bm25 = (
                                build_indexes(

                                    doc_chunks,

                                    doc_embeddings

                                )
                            )

                            doc_results = hybrid_search(

                                question=search_question,

                                index=doc_index,

                                bm25_index=doc_bm25,

                                chunks=doc_chunks,

                                candidate_k=candidate_k

                            )

                            candidates.extend(

                                doc_results[:candidate_k]

                            )

                        candidates.sort(

                            key=lambda item:
                                item["rrf_score"],

                            reverse=True

                        )

                    else:

                        candidates = hybrid_search(

                            question=search_question,

                            index=index,

                            bm25_index=bm25_index,

                            chunks=chunks,

                            candidate_k=candidate_k

                        )

                        candidates = candidates[
                            :candidate_k
                        ]


                    results = candidates


            retrieval_time = (

                time.perf_counter()
                - retrieval_start

            )


            # ==================================
            # CROSS-ENCODER RE-RANKING
            # ==================================

            if retrieval_mode.startswith("C"):

                rerank_start = time.perf_counter()

                with st.spinner(
                    "Re-ranking relevant evidence..."
                ):

                    results = rerank_results(

                        search_question,

                        results

                    )

                rerank_time = (

                    time.perf_counter()
                    - rerank_start

                )


            # ==================================
            # SELECT FINAL EVIDENCE
            # ==================================

            results = select_results(

                results,

                top_k=top_k,

                balanced=comparison_mode

            )


        # ==================================
        # GEMINI ANSWER GENERATION
        # ==================================

        generation_start = time.perf_counter()

        with st.spinner(
            "ResearchAI is generating your answer..."
        ):

            answer = generate_answer(

                question=question,

                results=results,

                documents=active_documents,

                history=history,

                full_document=full_document

            )


        generation_time = (

            time.perf_counter()
            - generation_start

        )


        response_time = (

            time.perf_counter()
            - total_start

        )


        # ==================================
        # STORE RESPONSE
        # ==================================

        assistant_message = {

            "role": "assistant",

            "content": answer,

            "mode": mode,

            "sources": results,

            "search_question": search_question,

            "full_document": full_document,

            "retrieval_time": retrieval_time,

            "rerank_time": rerank_time,

            "rewrite_time": rewrite_time,

            "generation_time": generation_time,

            "response_time": response_time

        }


        # ==================================
        # RECORD EXPERIMENT DATA
        # ==================================

        if not full_document:

            experiment_log = {

                "question": question,

                "search_question": search_question,

                "algorithm": retrieval_mode,

                "collection_id": collection_id,

                "active_documents": "; ".join(

                    document_labels[doc_id]

                    for doc_id in selected_ids

                ),

                "controlled_experiment":
                    experiment_mode,

                "top_k": top_k,

                "candidate_k": candidate_k,

                "retrieved_chunks": len(results),

                "rewrite_time_seconds":
                    round(rewrite_time, 4),

                "retrieval_time_seconds":
                    round(retrieval_time, 4),

                "rerank_time_seconds":
                    round(rerank_time, 4),

                "generation_time_seconds":
                    round(generation_time, 4),

                "total_response_seconds":
                    round(response_time, 4),

                "retrieved_chunk_ids": "; ".join(

                    str(result["chunk_id"])

                    for result in results

                ),

                "retrieved_sources": "; ".join(

                    f"{result['document_id']}, "
                    f"p. {result['page']}"

                    for result in results

                ),

                "answer": answer

            }

            st.session_state.experiment_logs.append(

                experiment_log

            )


    except Exception as e:

        assistant_message = {

            "role": "assistant",

            "content": (

                "Unable to generate an answer.\n\n"

                f"Error: {e}"

            ),

            "error": True,

            "sources": []

        }


    st.session_state.messages.append(

        assistant_message

    )

    st.rerun()
