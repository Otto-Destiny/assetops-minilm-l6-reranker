from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .data import make_option_doc


METRIC_COLUMNS = [
    "top1_accuracy",
    "exact_match_at_k",
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "mrr",
    "ndcg_at_k",
]


def score_query_docs(
    model: Any,
    tokenizer: Any,
    query: str,
    docs: Sequence[str],
    max_length: int,
    device: str,
    batch_size: int = 64,
) -> List[float]:
    import torch

    scores: List[float] = []
    model.eval()

    for start in range(0, len(docs), batch_size):
        batch_docs = list(docs[start : start + batch_size])
        enc = tokenizer(
            [query] * len(batch_docs),
            batch_docs,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {key: value.to(device) for key, value in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits.squeeze(-1)
            probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()
        scores.extend(probs)

    return scores


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    import numpy as np

    rels = np.asarray(relevances)[:k]
    if rels.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rels.size + 2))
    return float(np.sum(rels / discounts))


def ndcg_at_k(labels_ordered: Sequence[int], k: int) -> float:
    dcg = dcg_at_k(labels_ordered, k)
    ideal = sorted(labels_ordered, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_groups(
    model: Any,
    tokenizer: Any,
    groups: Sequence[Mapping[str, Any]],
    name: str,
    max_length: int,
    device: str,
    batch_size: int = 64,
):
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm

    rows: List[Dict[str, Any]] = []
    model.to(device)
    model.eval()

    for group in tqdm(groups, desc=f"Evaluating {name}"):
        query = group["query"]
        docs = group["docs"]
        labels = np.asarray(group["labels"], dtype=int)

        if labels.sum() == 0:
            continue

        scores = np.asarray(score_query_docs(model, tokenizer, query, docs, max_length, device, batch_size))
        order = np.argsort(-scores)
        ordered_labels = labels[order]

        k = int(labels.sum()) if group["kind"] == "mcq" else 1
        k = max(1, min(k, len(labels)))

        topk_labels = ordered_labels[:k]
        precision = float(topk_labels.sum() / k)
        recall = float(topk_labels.sum() / labels.sum())
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        exact_match = float(topk_labels.sum() == labels.sum() and k == labels.sum())
        top1_accuracy = float(ordered_labels[0] == 1)

        correct_ranks = np.where(ordered_labels == 1)[0]
        mrr = float(1.0 / (correct_ranks[0] + 1)) if len(correct_ranks) > 0 else 0.0
        ndcg = ndcg_at_k(ordered_labels, k)

        rows.append(
            {
                "model_stage": name,
                "kind": group["kind"],
                "source": group["source"],
                "group_id": group["group_id"],
                "num_candidates": len(labels),
                "num_correct": int(labels.sum()),
                "k": k,
                "top1_accuracy": top1_accuracy,
                "exact_match_at_k": exact_match,
                "precision_at_k": precision,
                "recall_at_k": recall,
                "f1_at_k": f1,
                "mrr": mrr,
                "ndcg_at_k": ndcg,
            }
        )

    df = pd.DataFrame(rows)
    overall = df.groupby(["model_stage", "kind"])[METRIC_COLUMNS].mean().reset_index()
    by_source = df.groupby(["model_stage", "kind", "source"])[METRIC_COLUMNS].mean().reset_index()
    return df, overall, by_source


def compare_overall_metrics(base_overall: Any, fine_overall: Any, fine_label: str):
    import pandas as pd

    base_tmp = base_overall.copy()
    fine_tmp = fine_overall.copy()
    base_tmp["eval_kind"] = base_tmp["kind"]
    fine_tmp["eval_kind"] = fine_tmp["kind"]

    comparison_rows: List[Dict[str, Any]] = []
    shared_kinds = sorted(set(base_tmp["eval_kind"]).intersection(set(fine_tmp["eval_kind"])))

    for kind in shared_kinds:
        base_row = base_tmp[base_tmp["eval_kind"] == kind].iloc[0]
        fine_row = fine_tmp[fine_tmp["eval_kind"] == kind].iloc[0]
        for metric in METRIC_COLUMNS:
            base_value = float(base_row[metric])
            fine_value = float(fine_row[metric])
            comparison_rows.append(
                {
                    "eval_kind": kind,
                    "metric": metric,
                    "base_model": base_value,
                    fine_label: fine_value,
                    "absolute_improvement": fine_value - base_value,
                    "relative_improvement_percent": (
                        (fine_value - base_value) / base_value * 100.0 if base_value != 0 else None
                    ),
                }
            )

    return pd.DataFrame(comparison_rows)


def rerank_candidates(
    model: Any,
    tokenizer: Any,
    query: str,
    candidates: Sequence[str],
    max_length: int,
    device: str,
    top_k: int = 5,
    batch_size: int = 64,
) -> List[Tuple[str, float]]:
    docs = [make_option_doc(candidate) for candidate in candidates]
    scores = score_query_docs(model, tokenizer, query, docs, max_length, device, batch_size)
    ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
    return ranked[:top_k]


def safe_stage_name(value: str | Path) -> str:
    text = Path(value).name if isinstance(value, Path) else str(value)
    cleaned = []
    for char in text:
        cleaned.append(char.lower() if char.isalnum() else "_")
    return "_".join("".join(cleaned).strip("_").split("_"))

