
import io
import json
import zipfile
import platform

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from statistical_analysis import (

    ALGORITHMS,

    RETRIEVAL_METRICS,

    ANSWER_METRICS,

    prepare_retrieval_data,

    prepare_answer_data,

    descriptive_statistics,

    paired_comparisons,

    calculate_inter_rater_agreement

)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(

    page_title="ResearchAI Statistical Lab",

    page_icon="📊",

    layout="wide"

)


# ==========================================
# METRIC DISPLAY NAMES
# ==========================================

METRIC_NAMES = {

    "precision": "Precision@K",

    "recall": "Recall@K",

    "f1": "F1-Score@K",

    "reciprocal_rank": "MRR@K",

    "hit_rate": "Hit Rate@K",

    "latency_seconds": "Retrieval Latency",

    "correctness": "Answer Correctness",

    "faithfulness": "Faithfulness",

    "completeness": "Completeness",

    "citation_accuracy": "Citation Accuracy",

    "answer_relevance": "Answer Relevance",

    "overall_score": "Overall Answer Score",

    "total_time_seconds": "End-to-End Latency"

}

SHORT_NAMES = {

    "A - FAISS": "FAISS",

    "B - Hybrid": "Hybrid",

    "C - Hybrid + Reranking": "Re-ranked"

}


# ==========================================
# CSV DOWNLOAD
# ==========================================

def download_csv(df, filename, label):

    st.download_button(

        label,

        data=df.to_csv(index=False),

        file_name=filename,

        mime="text/csv",

        key=filename

    )


# ==========================================
# GRAPH WITH CONFIDENCE INTERVALS
# ==========================================

def create_metric_graph(summary, metric):

    subset = summary[
        summary["metric"] == metric
    ].copy()

    subset = subset.set_index(
        "algorithm"
    ).reindex(ALGORITHMS).reset_index()

    labels = [

        SHORT_NAMES[name]

        for name in subset["algorithm"]

    ]

    means = subset[
        "mean"
    ].to_numpy(dtype=float)

    lower = subset[
        "ci_lower"
    ].to_numpy(dtype=float)

    upper = subset[
        "ci_upper"
    ].to_numpy(dtype=float)

    errors = np.vstack([

        np.maximum(means - lower, 0),

        np.maximum(upper - means, 0)

    ])

    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    bars = ax.bar(

        labels,

        means,

        color=[
            "#4C78A8",
            "#F2A541",
            "#59A14F"
        ],

        yerr=errors if np.isfinite(
            errors
        ).all() else None,

        capsize=5,

        edgecolor="black",

        linewidth=0.6

    )

    title = METRIC_NAMES.get(
        metric,
        metric
    )

    ax.set_title(title)

    if metric in ANSWER_METRICS + [
        "overall_score"
    ]:

        ax.set_ylabel("Mean score (1-5)")
        ax.set_ylim(0, 5.8)

    elif metric in [
        "latency_seconds",
        "total_time_seconds"
    ]:

        ax.set_ylabel("Time (seconds)")
        ax.set_ylim(bottom=0)

    else:

        ax.set_ylabel("Mean score")
        ax.set_ylim(0, 1.18)

    ax.bar_label(

        bars,

        fmt="%.3f",

        padding=4

    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    return fig


# ==========================================
# INTER-RATER AGREEMENT GRAPH
# ==========================================

def create_kappa_graph(agreement):

    fig, ax = plt.subplots(
        figsize=(8, 4.5)
    )

    labels = [

        METRIC_NAMES.get(metric, metric)

        for metric in agreement["metric"]

    ]

    values = agreement[
        "weighted_kappa"
    ].to_numpy(dtype=float)

    bars = ax.barh(

        labels,

        values,

        color="#4C78A8",

        edgecolor="black",

        linewidth=0.6

    )

    ax.set_xlim(-1.1, 1.1)

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Quadratic weighted Cohen's Kappa"
    )

    ax.set_title(
        "Inter-Rater Agreement"
    )

    ax.bar_label(

        bars,

        labels=[

            f"{value:.3f}"

            if np.isfinite(value)

            else ""

            for value in values

        ],

        padding=3

    )

    for index, value in enumerate(values):

        if not np.isfinite(value):

            ax.text(
                0.03,
                index,
                "Undefined",
                va="center"
            )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    fig.tight_layout()

    return fig


# ==========================================
# GRAPH EXPORT
# ==========================================

def figure_bytes(fig, format="png"):

    buffer = io.BytesIO()

    fig.savefig(

        buffer,

        format=format,

        dpi=300,

        bbox_inches="tight"

    )

    return buffer.getvalue()


# ==========================================
# CACHED STATISTICAL ANALYSIS
# ==========================================

@st.cache_data
def analyze_data(df, metrics, iterations, alpha):

    summary = descriptive_statistics(

        df,

        metrics,

        iterations

    )

    comparisons = paired_comparisons(

        df,

        metrics,

        alpha,

        iterations

    )

    return summary, comparisons


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📊 Statistical Lab")

    st.caption(
        "ResearchAI — Phase 10C"
    )

    retrieval_file = st.file_uploader(

        "Upload benchmark_results.csv",

        type=["csv"],

        key="retrieval_csv"

    )

    answer_file = st.file_uploader(

        "Upload answer_quality_detailed.csv",

        type=["csv"],

        key="answer_csv"

    )

    st.divider()

    alpha = st.selectbox(

        "Significance Level",

        [0.01, 0.05, 0.10],

        index=1

    )

    iterations = st.selectbox(

        "Bootstrap Iterations",

        [1000, 5000, 10000],

        index=1

    )

    st.caption(
        "Fixed bootstrap random seed: 42"
    )

    st.caption(
        "Holm correction is applied separately "
        "to retrieval and answer test families."
    )


# ==========================================
# MAIN HEADER
# ==========================================

st.title("📊 ResearchAI Statistical Analysis")

st.caption(

    "Descriptive statistics, paired comparisons, "
    "confidence intervals and inter-rater agreement."

)

if retrieval_file is None and answer_file is None:

    st.info(

        "Upload retrieval results, answer ratings "
        "or both to begin."

    )

    st.stop()


# ==========================================
# ANALYZE RETRIEVAL RESULTS
# ==========================================

retrieval_df = None
retrieval_summary = None
retrieval_tests = None

if retrieval_file is not None:

    try:

        retrieval_df = prepare_retrieval_data(

            pd.read_csv(retrieval_file)

        )

        retrieval_summary, retrieval_tests = (

            analyze_data(

                retrieval_df,

                RETRIEVAL_METRICS,

                iterations,

                alpha

            )

        )

    except Exception as e:

        st.error(
            f"Retrieval data error: {e}"
        )


# ==========================================
# ANALYZE ANSWER RESULTS
# ==========================================

ratings_df = None
answer_df = None
answer_summary = None
answer_tests = None
agreement = None
answer_metrics = []

if answer_file is not None:

    try:

        ratings_df, answer_df, answer_metrics = (

            prepare_answer_data(

                pd.read_csv(answer_file)

            )

        )

        answer_summary, answer_tests = (

            analyze_data(

                answer_df,

                answer_metrics,

                iterations,

                alpha

            )

        )

        agreement = calculate_inter_rater_agreement(

            ratings_df

        )

    except Exception as e:

        st.error(
            f"Answer evaluation error: {e}"
        )


# ==========================================
# DATASET CONSISTENCY CHECK
# ==========================================

if retrieval_df is not None and answer_df is not None:

    retrieval_questions = set(

        retrieval_df["question_id"]

    )

    answer_questions = set(

        answer_df["question_id"]

    )

    if retrieval_questions != answer_questions:

        st.warning(

            "Retrieval and answer files contain "
            "different question sets. Analyze them "
            "separately and do not claim a matched "
            "end-to-end experiment."

        )

    else:

        st.caption(

            "Question IDs match across both files. "
            "Verify that the original PDFs, questions "
            "and retrieval settings also match."

        )


# ==========================================
# OVERVIEW METRICS
# ==========================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(

    "Retrieval Questions",

    retrieval_df["question_id"].nunique()

    if retrieval_df is not None else 0

)

col2.metric(

    "Evaluated Answers",

    len(answer_df)

    if answer_df is not None else 0

)

col3.metric(

    "Human Ratings",

    len(ratings_df)

    if ratings_df is not None else 0

)

col4.metric(

    "Algorithms",

    3

)

st.warning(

    "Confidence intervals and tests treat questions "
    "as the analysis units. Questions from the same "
    "paper may be correlated. Interpret inferential "
    "results as exploratory."

)


# ==========================================
# TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "Retrieval Statistics",

    "Answer Statistics",

    "Inter-Rater Agreement",

    "Hypothesis Testing",

    "Research Export"

])


# ==========================================
# TAB 1: RETRIEVAL STATISTICS
# ==========================================

with tab1:

    st.subheader(
        "Retrieval Performance"
    )

    if retrieval_summary is None:

        st.info(
            "Upload valid retrieval results."
        )

    else:

        st.dataframe(

            retrieval_summary.round(4),

            use_container_width=True

        )

        download_csv(

            retrieval_summary,

            "retrieval_statistics.csv",

            "Download Retrieval Statistics"

        )

        metric = st.selectbox(

            "Select Retrieval Metric",

            RETRIEVAL_METRICS,

            format_func=lambda m:
                METRIC_NAMES[m]

        )

        fig = create_metric_graph(

            retrieval_summary,

            metric

        )

        st.pyplot(fig)

        st.caption(
            "Error bars: 95% bootstrap "
            "confidence intervals for the mean."
        )

        st.download_button(

            "Download Retrieval Graph",

            data=figure_bytes(fig),

            file_name=f"retrieval_{metric}.png",

            mime="image/png"

        )

        plt.close(fig)


# ==========================================
# TAB 2: ANSWER STATISTICS
# ==========================================

with tab2:

    st.subheader(
        "Answer Quality Performance"
    )

    if answer_summary is None:

        st.info(
            "Upload valid human evaluation results."
        )

    else:

        st.dataframe(

            answer_summary.round(4),

            use_container_width=True

        )

        download_csv(

            answer_summary,

            "answer_statistics.csv",

            "Download Answer Statistics"

        )

        metric = st.selectbox(

            "Select Answer Metric",

            answer_metrics,

            format_func=lambda m:
                METRIC_NAMES[m]

        )

        fig = create_metric_graph(

            answer_summary,

            metric

        )

        st.pyplot(fig)

        st.download_button(

            "Download Answer Graph",

            data=figure_bytes(fig),

            file_name=f"answer_{metric}.png",

            mime="image/png"

        )

        plt.close(fig)


# ==========================================
# TAB 3: INTER-RATER AGREEMENT
# ==========================================

with tab3:

    st.subheader(
        "Independent Human Evaluator Agreement"
    )

    if agreement is None:

        st.info(

            "Upload ratings from both authors."

        )

    else:

        st.dataframe(

            agreement.round(4),

            use_container_width=True

        )

        fig = create_kappa_graph(
            agreement
        )

        st.pyplot(fig)

        st.caption(

            "Undefined Kappa can occur when both "
            "evaluators assign the same constant "
            "rating to every answer."

        )

        download_csv(

            agreement,

            "inter_rater_agreement.csv",

            "Download Agreement Results"

        )

        plt.close(fig)


# ==========================================
# TAB 4: HYPOTHESIS TESTING
# ==========================================

with tab4:

    st.subheader(
        "Paired Wilcoxon Signed-Rank Tests"
    )

    st.write(

        "Each comparison pairs scores from "
        "the same evaluation question."

    )

    available_tests = []

    if retrieval_tests is not None:

        available_tests.append(

            ("Retrieval", retrieval_tests)

        )

    if answer_tests is not None:

        available_tests.append(

            ("Answer Quality", answer_tests)

        )

    for family, tests in available_tests:

        st.markdown(f"### {family}")

        st.dataframe(

            tests.round(4),

            use_container_width=True

        )

        significant_count = int(

            tests["significant"].sum()

        )

        st.metric(

            "Significant Comparisons",

            f"{significant_count}/{len(tests)}"

        )

        for _, row in tests.iterrows():

            if not np.isfinite(
                row["adjusted_p_value"]
            ):

                continue

            if row["significant"]:

                direction = (

                    -row["mean_difference"]

                    if row["lower_is_better"]

                    else row["mean_difference"]

                )

                interpretation = (

                    "improvement"

                    if direction > 0

                    else "degradation"

                    if direction < 0

                    else "no mean change"

                )

                st.write(

                    f"**{METRIC_NAMES.get(row['metric'], row['metric'])}:** "

                    f"{row['proposed']} versus "

                    f"{row['baseline']} — "

                    f"significant difference, "

                    f"{interpretation} in the mean; "

                    f"adjusted p = "

                    f"{row['adjusted_p_value']:.4g}."

                )

        filename = (

            family.lower().replace(" ", "_")

            + "_hypothesis_tests.csv"

        )

        download_csv(

            tests,

            filename,

            f"Download {family} Tests"

        )

    st.info(

        "A non-significant result does not prove "
        "that two algorithms are equivalent. "
        "Report effect sizes and uncertainty "
        "alongside adjusted p-values."

    )


# ==========================================
# TAB 5: COMPLETE RESEARCH EXPORT
# ==========================================

with tab5:

    st.subheader(
        "Export Research Analysis Package"
    )

    st.write(

        "Download statistical tables, hypothesis "
        "tests and publication-quality graphs "
        "in a single ZIP archive."

    )

    if st.button(

        "Prepare Research Export",

        use_container_width=True

    ):

        buffer = io.BytesIO()

        with zipfile.ZipFile(

            buffer,

            mode="w",

            compression=zipfile.ZIP_DEFLATED

        ) as archive:

            tables = {

                "retrieval_statistics.csv":
                    retrieval_summary,

                "retrieval_hypothesis_tests.csv":
                    retrieval_tests,

                "answer_statistics.csv":
                    answer_summary,

                "answer_hypothesis_tests.csv":
                    answer_tests,

                "inter_rater_agreement.csv":
                    agreement

            }

            for filename, table in tables.items():

                if table is not None:

                    archive.writestr(

                        f"tables/{filename}",

                        table.to_csv(index=False)

                    )

            graph_groups = [

                (
                    "retrieval",
                    retrieval_summary,
                    RETRIEVAL_METRICS
                ),

                (
                    "answer",
                    answer_summary,
                    answer_metrics
                )

            ]

            for prefix, summary, metrics in graph_groups:

                if summary is None:

                    continue

                for metric in metrics:

                    fig = create_metric_graph(

                        summary,

                        metric

                    )

                    for extension in ["png", "pdf"]:

                        archive.writestr(

                            f"graphs/{prefix}_{metric}.{extension}",

                            figure_bytes(

                                fig,

                                extension

                            )

                        )

                    plt.close(fig)

            if agreement is not None:

                fig = create_kappa_graph(
                    agreement
                )

                archive.writestr(

                    "graphs/inter_rater_agreement.png",

                    figure_bytes(fig)

                )

                archive.writestr(

                    "graphs/inter_rater_agreement.pdf",

                    figure_bytes(fig, "pdf")

                )

                plt.close(fig)

            metadata = {

                "alpha": alpha,

                "bootstrap_iterations": iterations,

                "confidence_level": 0.95,

                "bootstrap_seed": 42,

                "statistical_test":
                    "Two-sided paired Wilcoxon",

                "multiple_test_correction":
                    "Holm",

                "agreement_metric":
                    "Quadratic weighted Cohen's Kappa",

                "effect_size":
                    "Rank-biserial correlation",

                "python_version":
                    platform.python_version(),

                "operating_system":
                    platform.platform(),

                "processor":
                    platform.processor(),

                "limitations": [

                    "Question-level analysis",

                    "Possible within-paper dependence",

                    "Exploratory statistical inference",

                    "Confidence intervals are not "
                    "multiplicity-adjusted"

                ]

            }

            archive.writestr(

                "experiment_metadata.json",

                json.dumps(
                    metadata,
                    indent=4
                )

            )

        st.session_state["research_zip"] = (

            buffer.getvalue()

        )

    if "research_zip" in st.session_state:

        st.download_button(

            "Download Research Analysis ZIP",

            data=st.session_state["research_zip"],

            file_name="ResearchAI_Statistical_Results.zip",

            mime="application/zip",

            use_container_width=True

        )
