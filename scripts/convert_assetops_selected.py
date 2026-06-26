from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List


SYSTEM_PROMPT = (
    "You are ASTRIS, an industrial maintenance AI assistant. "
    "You help with predictive maintenance, anomaly detection, RUL analysis, "
    "failure-mode reasoning, sensor interpretation, rule-based monitoring, "
    "asset diagnostics, and maintenance planning. "
    "Be practical, structured, and do not invent sensor values that were not provided."
)

MCQ_FILES = [
    "data/failuresensoriq_standard/all.jsonl",
    "data/failuresensoriq_standard/all_multi_answers.jsonl",
]

WORKFLOW_FILES = [
    "data/task/failure_mapping_senarios.jsonl",
    "data/task/phm_utterance.jsonl",
    "data/task/rule_monitoring_scenarios.jsonl",
    "data/asset/compressor_utterance.jsonl",
    "data/asset/hydrolicpump_utterance.jsonl",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def audit_jsonl_tree(base_dir: Path, preview_rows: int = 2) -> None:
    for file in sorted(base_dir.glob("data/**/*.jsonl")):
        rows = read_jsonl(file)
        key_counter: Counter[str] = Counter()
        for row in rows:
            key_counter.update(row.keys())

        print("\n" + "=" * 100)
        print("FILE:", file)
        print("ROWS:", len(rows))
        print("KEYS:", sorted(key_counter.keys()))
        print("\nFIRST ROWS:")
        for row in rows[:preview_rows]:
            for key, value in row.items():
                text = str(value).replace("\n", " ")
                print(f"{key}: {text[:700]}")
            print("-" * 80)


def make_mcq_input(row: Dict[str, Any]) -> str:
    question = str(row.get("question", "")).strip()
    options = row.get("options", [])
    option_ids = row.get("option_ids", [])
    options_text = "\n".join(f"{oid}. {opt}" for oid, opt in zip(option_ids, options))
    return f"{question}\n\nOptions:\n{options_text}"


def make_mcq_output(row: Dict[str, Any]) -> str:
    selected = [
        f"{oid}. {option}"
        for oid, option, is_correct in zip(row.get("option_ids", []), row.get("options", []), row.get("correct", []))
        if is_correct
    ]
    if not selected:
        return ""
    if len(selected) == 1:
        return f"The correct answer is {selected[0]}."
    return "The correct answers are: " + "; ".join(selected) + "."


def make_workflow_output(row: Dict[str, Any]) -> str:
    fields = [
        ("Asset/entity", row.get("entity", "")),
        ("Task type", row.get("category", "")),
        ("Known or suspected failure event", row.get("failure_event", "")),
        ("Relevant sensors to prioritize", row.get("relevant_sensors", "")),
        ("Agent/tool routing", row.get("hint", "")),
        ("Expected analysis", row.get("characteristic_form", "")),
    ]
    parts = ["I would handle this as an industrial maintenance workflow."]
    for label, value in fields:
        value = str(value).strip()
        if value:
            parts.append(f"{label}: {value}.")
    parts.append(
        "The final answer should be structured, should explain the maintenance reasoning, "
        "and should avoid inventing exact readings unless the data is provided."
    )
    return "\n".join(parts)


def make_message(user_text: str, assistant_text: str) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
    }


def build_sft_items(base_dir: Path, seed: int, mcq_cap: int, workflow_upsample: int) -> tuple[list, list, dict]:
    rng = random.Random(seed)
    mcq_items = []
    workflow_items = []
    seen = set()

    for file in [base_dir / path for path in MCQ_FILES]:
        for row in read_jsonl(file):
            user_text = make_mcq_input(row)
            assistant_text = make_mcq_output(row)
            key = ("mcq", user_text, assistant_text)
            if user_text and assistant_text and key not in seen:
                seen.add(key)
                mcq_items.append(make_message(user_text, assistant_text))

    for file in [base_dir / path for path in WORKFLOW_FILES]:
        for row in read_jsonl(file):
            user_text = str(row.get("text", "")).strip()
            assistant_text = make_workflow_output(row)
            key = ("workflow", user_text, assistant_text)
            if user_text and assistant_text and key not in seen:
                seen.add(key)
                workflow_items.append(make_message(user_text, assistant_text))

    full_items = mcq_items + workflow_items
    rng.shuffle(full_items)

    balanced_mcq = rng.sample(mcq_items, min(mcq_cap, len(mcq_items)))
    balanced_workflow = workflow_items * workflow_upsample
    balanced_items = balanced_mcq + balanced_workflow
    rng.shuffle(balanced_items)

    summary = {
        "mcq_items": len(mcq_items),
        "workflow_items": len(workflow_items),
        "full_sft_rows": len(full_items),
        "balanced_sft_rows": len(balanced_items),
    }
    return full_items, balanced_items, summary


def write_jsonl(path: Path, items: Iterable[Dict[str, Any]], overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit AssetOps JSONL files or convert selected rows to SFT JSONL.")
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("processed_data"))
    parser.add_argument("--audit", action="store_true", help="Print JSONL row/key previews instead of writing SFT files.")
    parser.add_argument("--preview-rows", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mcq-cap", type=int, default=3000)
    parser.add_argument("--workflow-upsample", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit:
        audit_jsonl_tree(args.base_dir, preview_rows=args.preview_rows)
        return

    full_items, balanced_items, summary = build_sft_items(
        args.base_dir,
        seed=args.seed,
        mcq_cap=args.mcq_cap,
        workflow_upsample=args.workflow_upsample,
    )
    full_path = args.output_dir / "assetops_clean_full_sft.jsonl"
    balanced_path = args.output_dir / "assetops_clean_balanced_sft.jsonl"
    write_jsonl(full_path, full_items, overwrite=args.overwrite)
    write_jsonl(balanced_path, balanced_items, overwrite=args.overwrite)

    for key, value in summary.items():
        print(f"{key}: {value}")
    print("Saved:", full_path)
    print("Saved:", balanced_path)


if __name__ == "__main__":
    main()
