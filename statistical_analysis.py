
import itertools
import warnings

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon, rankdata
from sklearn.metrics import cohen_kappa_score


# ==========================================
# CONFIGURATION
# ==========================================

ALGORITHMS = [
    "A - FAISS",
    "B - Hybrid",
    "C - Hybrid + Reranking"
]

RETRIEVAL_METRICS = [
    "precision",
    "recall",
    "f1",
    "reciprocal_rank",
    "hit_rate",
    "latency_seconds"
]

ANSWER_METRICS = [
    "correctness",
    "faithfulness",
    "completeness",
    "citation_accuracy",
    "answer_relevance"
]


# ==========================================
# VALIDATE PAIRED DATA
# ==========================================

def validate_paired_data(df, metrics):

    required = {
        "question_id",
        "algorithm",
        *metrics
    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df.empty:

        raise ValueError("Dataset is empty.")

    if df["question_id"].isna().any():

        raise ValueError(
            "Missing question identifiers."
        )

    if set(df["algorithm"]) != set(ALGORITHMS):

        raise ValueError(
            "All three retrieval algorithms "
            "must be present."
        )

    if df.duplicated(
        ["question_id", "algorithm"]
    ).any():

        raise ValueError(
            "Duplicate question-algorithm rows."
        )

    df = df.copy()

    for metric in metrics:

        df[metric] = pd.to_numeric(
            df[metric],
            errors="raise"
        )

        if not np.isfinite(df[metric]).all():

            raise ValueError(
                f"Invalid values in {metric}."
            )

    counts = df.groupby(
        "question_id"
    )["algorithm"].nunique()

    if not (counts == 3).all():

        raise ValueError(
            "Every question must have results "
            "for all three algorithms."
        )

    return df


# ==========================================
# BOOTSTRAP CONFIDENCE INTERVAL
# ==========================================

def bootstrap_ci(
    values,
    iterations=5000,
    confidence=0.95,
    seed=42
):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) < 2:

        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    samples = rng.choice(
        values,
        size=(iterations, len(values)),
        replace=True
    )

    means = samples.mean(axis=1)

    alpha = 1 - confidence

    lower = np.quantile(
        means,
        alpha / 2
    )

    upper = np.quantile(
        means,
        1 - alpha / 2
    )

    return float(lower), float(upper)


# ==========================================
# DESCRIPTIVE STATISTICS
# ==========================================

def descriptive_statistics(
    df,
    metrics,
    iterations=5000
):

    rows = []

    for algorithm in ALGORITHMS:

        subset = df[
            df["algorithm"] == algorithm
        ]

        for metric in metrics:

            values = subset[
                metric
            ].to_numpy(dtype=float)

            lower, upper = bootstrap_ci(
                values,
                iterations=iterations
            )

            rows.append({

                "algorithm": algorithm,

                "metric": metric,

                "n": len(values),

                "mean": float(
                    np.mean(values)
                ),

                "median": float(
                    np.median(values)
                ),

                "std": float(
                    np.std(values, ddof=1)
                ) if len(values) > 1 else np.nan,

                "minimum": float(
                    np.min(values)
                ),

                "maximum": float(
                    np.max(values)
                ),

                "ci_lower": lower,

                "ci_upper": upper

            })

    return pd.DataFrame(rows)


# ==========================================
# RANK-BISERIAL EFFECT SIZE
# ==========================================

def rank_biserial_effect(
    baseline,
    proposed
):

    differences = (
        np.asarray(proposed, dtype=float)
        - np.asarray(baseline, dtype=float)
    )

    differences = np.round(
        differences,
        12
    )

    differences = differences[
        differences != 0
    ]

    if len(differences) == 0:

        return 0.0

    ranks = rankdata(
        np.abs(differences)
    )

    positive = ranks[
        differences > 0
    ].sum()

    negative = ranks[
        differences < 0
    ].sum()

    total = positive + negative

    return float(
        (positive - negative) / total
    )


# ==========================================
# HOLM MULTIPLE TEST CORRECTION
# ==========================================

def holm_correction(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid = np.flatnonzero(
        np.isfinite(p_values)
    )

    ordered = valid[
        np.argsort(p_values[valid])
    ]

    m = len(ordered)

    previous = 0.0

    for rank, index in enumerate(ordered):

        corrected = (
            (m - rank) * p_values[index]
        )

        corrected = max(
            previous,
            corrected
        )

        corrected = min(
            corrected,
            1.0
        )

        adjusted[index] = corrected

        previous = corrected

    return adjusted


# ==========================================
# PAIRED STATISTICAL COMPARISONS
# ==========================================

def paired_comparisons(
    df,
    metrics,
    alpha=0.05,
    iterations=5000
):

    rows = []

    comparisons = list(
        itertools.combinations(
            ALGORITHMS,
            2
        )
    )

    for metric in metrics:

        pivot = df.pivot(

            index="question_id",

            columns="algorithm",

            values=metric

        )

        for baseline, proposed in comparisons:

            paired = pivot[
                [baseline, proposed]
            ].dropna()

            a = paired[
                baseline
            ].to_numpy(dtype=float)

            b = paired[
                proposed
            ].to_numpy(dtype=float)

            differences = np.round(
                b - a,
                12
            )

            if len(a) < 2:

                statistic = np.nan
                p_value = np.nan

            elif np.all(differences == 0):

                statistic = 0.0
                p_value = 1.0

            else:

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "ignore",
                        UserWarning
                    )

                    test = wilcoxon(

                        differences,

                        alternative="two-sided",

                        zero_method="wilcox",

                        method="auto"

                    )

                statistic = float(
                    test.statistic
                )

                p_value = float(
                    test.pvalue
                )

            mean_a = float(np.mean(a))
            mean_b = float(np.mean(b))

            difference = mean_b - mean_a

            lower, upper = bootstrap_ci(

                differences,

                iterations=iterations

            )

            lower_is_better = (

                "latency" in metric
                or "time_seconds" in metric

            )

            direction = (
                -1 if lower_is_better else 1
            )

            relative_improvement = (

                direction * difference
                / abs(mean_a) * 100

                if mean_a != 0 else np.nan

            )

            rows.append({

                "metric": metric,

                "baseline": baseline,

                "proposed": proposed,

                "paired_questions": len(a),

                "baseline_mean": mean_a,

                "proposed_mean": mean_b,

                "mean_difference": difference,

                "difference_ci_lower": lower,

                "difference_ci_upper": upper,

                "relative_improvement_percent":
                    relative_improvement,

                "wilcoxon_statistic": statistic,

                "p_value": p_value,

                "rank_biserial_effect":
                    rank_biserial_effect(a, b),

                "lower_is_better":
                    lower_is_better

            })

    results = pd.DataFrame(rows)

    results["adjusted_p_value"] = (
        holm_correction(
            results["p_value"]
        )
    )

    results["significant"] = (

        results["adjusted_p_value"] < alpha

    )

    return results


# ==========================================
# PREPARE RETRIEVAL RESULTS
# ==========================================

def prepare_retrieval_data(df):

    df = validate_paired_data(
        df,
        RETRIEVAL_METRICS
    )

    for metric in RETRIEVAL_METRICS:

        if metric == "latency_seconds":

            if (df[metric] < 0).any():

                raise ValueError(
                    "Negative latency detected."
                )

        elif not df[metric].between(0, 1).all():

            raise ValueError(
                f"{metric} must be between 0 and 1."
            )

    for column in [
        "top_k",
        "candidate_k",
        "repeats"
    ]:

        if column in df.columns:

            if df[column].nunique() != 1:

                raise ValueError(
                    f"Inconsistent {column} settings."
                )

    return df


# ==========================================
# PREPARE HUMAN EVALUATION RESULTS
# ==========================================

def prepare_answer_data(df):

    required = {

        "answer_id",

        "question_id",

        "algorithm",

        "evaluator",

        *ANSWER_METRICS

    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df = df.copy()

    if df.empty:

        raise ValueError(
            "Answer ratings are empty."
        )

    if df[list(required)].isna().any().any():

        raise ValueError(
            "Missing answer evaluation values."
        )

    if df.duplicated(
        ["answer_id", "evaluator"]
    ).any():

        raise ValueError(
            "Duplicate evaluator ratings."
        )

    if set(df["evaluator"]) != {

        "Author 1",
        "Author 2"

    }:

        raise ValueError(
            "Ratings from both authors are required."
        )

    counts = df.groupby(
        "answer_id"
    )["evaluator"].nunique()

    if not (counts == 2).all():

        raise ValueError(
            "Every answer must be rated "
            "by both authors."
        )

    metadata = df.groupby(
        "answer_id"
    )[["question_id", "algorithm"]].nunique()

    if (metadata > 1).any().any():

        raise ValueError(
            "Inconsistent answer identifiers."
        )

    for metric in ANSWER_METRICS:

        df[metric] = pd.to_numeric(
            df[metric],
            errors="raise"
        )

        valid = df[metric].isin(
            [1, 2, 3, 4, 5]
        )

        if not valid.all():

            raise ValueError(
                f"Invalid rating for {metric}."
            )

    df["overall_score"] = df[
        ANSWER_METRICS
    ].mean(axis=1)

    metrics = ANSWER_METRICS + [
        "overall_score"
    ]

    if "total_time_seconds" in df.columns:

        df["total_time_seconds"] = (
            pd.to_numeric(
                df["total_time_seconds"],
                errors="raise"
            )
        )

        if (
            not np.isfinite(
                df["total_time_seconds"]
            ).all()
            or (df["total_time_seconds"] < 0).any()
        ):

            raise ValueError(
                "Invalid response latency."
            )

        metrics.append(
            "total_time_seconds"
        )

    answer_level = df.groupby(

        [
            "answer_id",
            "question_id",
            "algorithm"
        ],

        as_index=False

    )[metrics].mean()

    answer_level = validate_paired_data(

        answer_level,

        metrics

    )

    return df, answer_level, metrics


# ==========================================
# INTER-RATER AGREEMENT
# ==========================================

def interpret_kappa(kappa):

    if not np.isfinite(kappa):

        return "Undefined"

    if kappa < 0:

        return "Below chance"

    if kappa <= 0.20:

        return "Slight"

    if kappa <= 0.40:

        return "Fair"

    if kappa <= 0.60:

        return "Moderate"

    if kappa <= 0.80:

        return "Substantial"

    return "Almost perfect"


def calculate_inter_rater_agreement(df):

    rows = []

    for metric in ANSWER_METRICS:

        pivot = df.pivot(

            index="answer_id",

            columns="evaluator",

            values=metric

        ).dropna()

        a = pivot["Author 1"].to_numpy()
        b = pivot["Author 2"].to_numpy()

        if len(a) < 2:

            kappa = np.nan

        elif len(set(a) | set(b)) == 1:

            # Kappa is undefined when both
            # evaluators use one identical score.

            kappa = np.nan

        else:

            kappa = cohen_kappa_score(

                a,

                b,

                labels=[1, 2, 3, 4, 5],

                weights="quadratic"

            )

        rows.append({

            "metric": metric,

            "paired_answers": len(a),

            "weighted_kappa": kappa,

            "exact_agreement": float(
                np.mean(a == b)
            ),

            "within_one_point": float(
                np.mean(np.abs(a - b) <= 1)
            ),

            "mean_absolute_disagreement": float(
                np.mean(np.abs(a - b))
            ),

            "interpretation":
                interpret_kappa(kappa)

        })

    return pd.DataFrame(rows)
