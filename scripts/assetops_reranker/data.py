from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .config import RerankerConfig
from .paths import REPO_ROOT


SELECTED_FILES: Mapping[str, Path] = {
    "mcq_single": Path("data/failuresensoriq_standard/all.jsonl"),
    "mcq_multi": Path("data/failuresensoriq_standard/all_multi_answers.jsonl"),
    "failure_mapping": Path("data/task/failure_mapping_senarios.jsonl"),
    "phm": Path("data/task/phm_utterance.jsonl"),
    "rule_monitoring": Path("data/task/rule_monitoring_scenarios.jsonl"),
    "compressor": Path("data/asset/compressor_utterance.jsonl"),
    "hydraulic_pump": Path("data/asset/hydrolicpump_utterance.jsonl"),
}

MCQ_SOURCES: Tuple[str, ...] = ("mcq_single", "mcq_multi")
WORKFLOW_SOURCES: Tuple[str, ...] = (
    "failure_mapping",
    "phm",
    "rule_monitoring",
    "compressor",
    "hydraulic_pump",
)


@dataclass
class RerankerData:
    train_pairs: List[Dict[str, Any]]
    eval_pairs: List[Dict[str, Any]]
    mcq_test_groups: List[Dict[str, Any]]
    workflow_test_groups: List[Dict[str, Any]]
    summary: Dict[str, Any]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def find_assetops_root(search_roots: Optional[Sequence[Path]] = None) -> Path:
    roots = list(search_roots or [REPO_ROOT, Path("/kaggle/input"), Path("/kaggle/working"), Path(".")])
    marker = Path("data/failuresensoriq_standard/all.jsonl")
    for root in roots:
        root = Path(root)
        direct = root / marker
        if direct.exists():
            return root.resolve()
        if not root.exists():
            continue
        for candidate in root.rglob("all.jsonl"):
            try:
                candidate.relative_to(root)
            except ValueError:
                continue
            if candidate.as_posix().endswith(marker.as_posix()):
                return candidate.parents[2].resolve()
    raise FileNotFoundError(
        "Could not find data/failuresensoriq_standard/all.jsonl. "
        "Pass --assetops-root if the data folder is not in this repo."
    )


def resolve_selected_files(assetops_root: Path) -> Dict[str, Path]:
    files = {name: assetops_root / relative for name, relative in SELECTED_FILES.items()}
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required AssetOpsBench files:\n" + "\n".join(missing))
    return files


def load_selected_rows(assetops_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    selected_files = resolve_selected_files(assetops_root)
    mcq_rows: List[Dict[str, Any]] = []
    workflow_rows: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

    for source_name in MCQ_SOURCES:
        rows = read_jsonl(selected_files[source_name])
        counts[source_name] = len(rows)
        for row in rows:
            row = dict(row)
            row["_source"] = source_name
            mcq_rows.append(row)

    for source_name in WORKFLOW_SOURCES:
        rows = read_jsonl(selected_files[source_name])
        counts[source_name] = len(rows)
        for row in rows:
            row = dict(row)
            row["_source"] = source_name
            workflow_rows.append(row)

    return mcq_rows, workflow_rows, counts


def split_rows(rows: Iterable[Dict[str, Any]], test_size: float = 0.1, seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = list(rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_test = max(1, int(len(rows) * test_size)) if rows else 0
    return rows[n_test:], rows[:n_test]


def make_option_doc(option: Any) -> str:
    return f"Candidate maintenance sensor, component, failure mode, or answer option: {option}"


def make_workflow_doc(row: Mapping[str, Any]) -> str:
    entity = str(row.get("entity", "")).strip()
    category = str(row.get("category", "")).strip()
    type_ = str(row.get("type", "")).strip()
    characteristic = str(row.get("characteristic_form", "")).strip()
    hint = str(row.get("hint", "")).strip()
    failure_event = str(row.get("failure_event", "")).strip()
    relevant_sensors = str(row.get("relevant_sensors", "")).strip()

    parts: List[str] = []
    if entity:
        parts.append(f"Asset/entity: {entity}.")
    if type_:
        parts.append(f"Agent/task type: {type_}.")
    if category:
        parts.append(f"Maintenance category: {category}.")
    if failure_event:
        parts.append(f"Failure event: {failure_event}.")
    if relevant_sensors:
        parts.append(f"Relevant sensors: {relevant_sensors}.")
    if hint:
        parts.append(f"Routing hint: {hint}")
    if characteristic:
        parts.append(f"Expected workflow: {characteristic}")
    return " ".join(parts).strip()


def make_mcq_pairs(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pairs: List[Dict[str, Any]] = []
    groups: List[Dict[str, Any]] = []

    for i, row in enumerate(rows):
        query = str(row.get("question", "")).strip()
        options = row.get("options", [])
        correct = row.get("correct", [])
        option_ids = row.get("option_ids", [str(j) for j in range(len(options))])

        if not query or not options or not correct:
            continue

        group_id = f"{row.get('_source')}::{row.get('id')}::{i}"
        docs: List[str] = []
        labels: List[int] = []

        for _oid, option, is_correct in zip(option_ids, options, correct):
            doc = make_option_doc(option)
            label = 1 if bool(is_correct) else 0
            pairs.append(
                {
                    "query": query,
                    "doc": doc,
                    "label": float(label),
                    "group_id": group_id,
                    "source": row.get("_source"),
                }
            )
            docs.append(doc)
            labels.append(label)

        if sum(labels) > 0:
            groups.append(
                {
                    "group_id": group_id,
                    "query": query,
                    "docs": docs,
                    "labels": labels,
                    "source": row.get("_source"),
                    "kind": "mcq",
                }
            )

    return pairs, groups


def make_workflow_pairs_and_groups(
    train_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    negatives_per_query: int = 4,
    eval_negatives: int = 9,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    train_docs = [doc for doc in (make_workflow_doc(row) for row in train_rows) if doc]
    test_docs = [doc for doc in (make_workflow_doc(row) for row in test_rows) if doc]
    all_docs = train_docs + test_docs
    train_pairs: List[Dict[str, Any]] = []
    test_groups: List[Dict[str, Any]] = []

    for i, row in enumerate(train_rows):
        query = str(row.get("text", "")).strip()
        pos_doc = make_workflow_doc(row)
        if not query or not pos_doc:
            continue

        group_id = f"workflow_train::{row.get('_source')}::{row.get('id')}::{i}"
        train_pairs.append(
            {
                "query": query,
                "doc": pos_doc,
                "label": 1.0,
                "group_id": group_id,
                "source": row.get("_source"),
            }
        )

        negative_pool = [doc for doc in train_docs if doc != pos_doc]
        for neg_doc in rng.sample(negative_pool, min(negatives_per_query, len(negative_pool))):
            train_pairs.append(
                {
                    "query": query,
                    "doc": neg_doc,
                    "label": 0.0,
                    "group_id": group_id,
                    "source": row.get("_source"),
                }
            )

    for i, row in enumerate(test_rows):
        query = str(row.get("text", "")).strip()
        pos_doc = make_workflow_doc(row)
        if not query or not pos_doc:
            continue

        negative_pool = [doc for doc in all_docs if doc != pos_doc]
        negs = rng.sample(negative_pool, min(eval_negatives, len(negative_pool)))
        docs = [pos_doc] + negs
        labels = [1] + [0] * len(negs)
        combined = list(zip(docs, labels))
        rng.shuffle(combined)
        shuffled_docs, shuffled_labels = zip(*combined)
        test_groups.append(
            {
                "group_id": f"workflow_test::{row.get('_source')}::{row.get('id')}::{i}",
                "query": query,
                "docs": list(shuffled_docs),
                "labels": list(shuffled_labels),
                "source": row.get("_source"),
                "kind": "workflow",
            }
        )

    return train_pairs, test_groups


def build_reranker_data(assetops_root: Path, config: RerankerConfig) -> RerankerData:
    mcq_rows, workflow_rows, source_counts = load_selected_rows(assetops_root)

    mcq_train_rows, mcq_test_rows = split_rows(mcq_rows, config.test_size, config.seed)
    workflow_train_rows, workflow_test_rows = split_rows(workflow_rows, config.test_size, config.seed)

    mcq_train_pairs, _mcq_train_groups = make_mcq_pairs(mcq_train_rows)
    mcq_test_pairs, mcq_test_groups = make_mcq_pairs(mcq_test_rows)
    workflow_train_pairs, workflow_test_groups = make_workflow_pairs_and_groups(
        workflow_train_rows,
        workflow_test_rows,
        config.negatives_per_workflow_query,
        config.eval_workflow_negatives,
        config.seed,
    )

    train_pairs = mcq_train_pairs + workflow_train_pairs
    if config.max_train_pairs is not None and len(train_pairs) > config.max_train_pairs:
        train_pairs = random.Random(config.seed).sample(train_pairs, config.max_train_pairs)
    random.Random(config.seed).shuffle(train_pairs)

    summary = {
        "assetops_root": str(assetops_root),
        "source_counts": source_counts,
        "mcq_rows": len(mcq_rows),
        "workflow_rows": len(workflow_rows),
        "mcq_train_rows": len(mcq_train_rows),
        "mcq_test_rows": len(mcq_test_rows),
        "workflow_train_rows": len(workflow_train_rows),
        "workflow_test_rows": len(workflow_test_rows),
        "train_pairs": len(train_pairs),
        "eval_pairs": len(mcq_test_pairs),
        "mcq_test_groups": len(mcq_test_groups),
        "workflow_test_groups": len(workflow_test_groups),
    }

    return RerankerData(
        train_pairs=train_pairs,
        eval_pairs=mcq_test_pairs,
        mcq_test_groups=mcq_test_groups,
        workflow_test_groups=workflow_test_groups,
        summary=summary,
    )

