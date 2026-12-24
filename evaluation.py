
def precision_at_k(
    retrieved_ids,
    relevant_ids,
    k=5
):

    if k <= 0:
        return 0.0

    retrieved = set(
        retrieved_ids[:k]
    )

    relevant = set(
        relevant_ids
    )

    hits = len(
        retrieved.intersection(relevant)
    )

    return hits / k


def recall_at_k(
    retrieved_ids,
    relevant_ids,
    k=5
):

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = set(
        retrieved_ids[:k]
    )

    hits = len(
        retrieved.intersection(relevant)
    )

    return hits / len(relevant)


def f1_score(precision, recall):

    if precision + recall == 0:
        return 0.0

    return (

        2 * precision * recall

        / (precision + recall)

    )


def reciprocal_rank(
    retrieved_ids,
    relevant_ids
):

    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id in relevant:

            return 1.0 / rank

    return 0.0


def hit_rate_at_k(
    retrieved_ids,
    relevant_ids,
    k=5
):

    retrieved = set(
        retrieved_ids[:k]
    )

    relevant = set(
        relevant_ids
    )

    return float(
        bool(
            retrieved.intersection(relevant)
        )
    )


def evaluate_retrieval(
    retrieved_ids,
    relevant_ids,
    k=5
):

    if not relevant_ids:

        raise ValueError(
            "Ground-truth relevance labels "
            "are required."
        )

    precision = precision_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    recall = recall_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    return {

        "precision": precision,

        "recall": recall,

        "f1": f1_score(
            precision,
            recall
        ),

        "reciprocal_rank": reciprocal_rank(
            retrieved_ids[:k],
            relevant_ids
        ),

        "hit_rate": hit_rate_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )

    }
