from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from assetops_reranker.artifacts import zip_directory
from assetops_reranker.paths import METRICS_ARTIFACTS_DIR, MODEL_ARTIFACTS_DIR

DEFAULT_REPO_ID = "DestinyOtto/astris-minilm-l6-assetops-reranker"


def build_hf_model_card(repo_id: str) -> str:
    return f"""---
language:
- en
license: apache-2.0
library_name: transformers
base_model: cross-encoder/ms-marco-MiniLM-L6-v2
datasets:
- ibm-research/AssetOpsBench
tags:
- reranker
- cross-encoder
- predictive-maintenance
- industrial-ai
- manufacturing
- asset-operations
- assetopsbench
metrics:
- accuracy
- f1
- mrr
- ndcg
pipeline_tag: text-classification
---

# ASTRIS MiniLM-L6 AssetOps Reranker

This model is a fine-tuned cross-encoder reranker based on `cross-encoder/ms-marco-MiniLM-L6-v2`.

It was fine-tuned for industrial maintenance and asset operations ranking tasks using selected clean examples from `ibm-research/AssetOpsBench`.

## Intended Use

This reranker scores `(query, candidate)` pairs for maintenance retrieval workflows. It can be used after initial embedding retrieval to rerank candidate passages, sensors, failure modes, diagnostic hypotheses, work-order actions, or maintenance knowledge chunks.

## Training Data

Selected clean AssetOpsBench files were used:

- `failuresensoriq_standard/all.jsonl`
- `failuresensoriq_standard/all_multi_answers.jsonl`
- `task/failure_mapping_senarios.jsonl`
- `task/phm_utterance.jsonl`
- `task/rule_monitoring_scenarios.jsonl`
- `asset/compressor_utterance.jsonl`
- `asset/hydrolicpump_utterance.jsonl`

The perturbed AssetOpsBench files were not used for training in this run.

## Evaluation

Corrected evaluation compares two separately loaded models on the same held-out AssetOpsBench groups: the raw base model and the fine-tuned ASTRIS reranker.

- MCQ top-1 accuracy: `35.10%` raw base to `79.73%` fine-tuned
- MCQ exact match@k: `15.32%` raw base to `67.55%` fine-tuned
- MCQ nDCG@k: `0.3464` raw base to `0.7717` fine-tuned
- Workflow top-1 accuracy: `96.77%` raw base to `100.00%` fine-tuned

## Usage

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

query = "For compressor, what are the key failure modes when speed has abnormal readings?"
candidates = ["valve fault", "cooling system fault", "compressor stall", "damaged impeller", "misalignment"]

inputs = tokenizer([query] * len(candidates), candidates, padding=True, truncation=True, return_tensors="pt")

with torch.no_grad():
    scores = torch.sigmoid(model(**inputs).logits.squeeze(-1))

ranked = sorted(zip(candidates, scores.tolist()), key=lambda x: x[1], reverse=True)
print(ranked)
```

## Citation

```bibtex
@misc{{patel2025assetopsbenchbenchmarkingaiagents,
  title={{AssetOpsBench: Benchmarking AI Agents for Task Automation in Industrial Asset Operations and Maintenance}},
  author={{Dhaval Patel and Shuxin Lin and James Rayfield and Nianjun Zhou and Roman Vaculin and Natalia Martinez and Fearghal O'donncha and Jayant Kalagnanam}},
  year={{2025}},
  eprint={{2506.03828}},
  archivePrefix={{arXiv}},
  primaryClass={{cs.AI}},
  url={{https://arxiv.org/abs/2506.03828}}
}}
```

## Limitations

This model is a reranking component, not the only source of truth for safety-critical maintenance decisions. It scores query-candidate relevance; it does not directly calculate RUL, inspect raw sensor time series, or replace certified maintenance judgment.
"""


def write_hf_model_card(model_dir: Path, repo_id: str, overwrite: bool = False) -> Path:
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    readme_path = model_dir / "README.md"
    if readme_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing model card: {readme_path}")
    readme_path.write_text(build_hf_model_card(repo_id), encoding="utf-8")
    return readme_path


def publish_to_hf(model_dir: Path, repo_id: str, token: Optional[str], metrics_dir: Optional[Path], private: bool) -> None:
    from huggingface_hub import HfApi

    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF token missing. Set HF_TOKEN or pass --token.")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload fine-tuned ASTRIS MiniLM-L6 reranker",
    )
    if metrics_dir is not None and metrics_dir.exists():
        api.upload_folder(
            folder_path=str(metrics_dir),
            path_in_repo="metrics",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload corrected raw-vs-finetuned reranker metrics",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package reranker artifacts and optionally prepare/publish Hugging Face files.")
    parser.add_argument("--model-dir", type=Path, default=None, help="Trained model directory to archive.")
    parser.add_argument("--metrics-dir", type=Path, default=None, help="Metrics directory to archive.")
    parser.add_argument("--model-zip-name", default=None, help="Output zip filename for the model archive.")
    parser.add_argument("--metrics-zip-name", default=None, help="Output zip filename for the metrics archive.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing zip.")
    parser.add_argument("--write-hf-card", action="store_true", help="Write README.md model card into --model-dir.")
    parser.add_argument("--publish-to-hf", action="store_true", help="Upload --model-dir and optional --metrics-dir to Hugging Face.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--token", default=None, help="HF token. Defaults to HF_TOKEN environment variable.")
    parser.add_argument("--public", action="store_true", help="Create/use a public HF repo instead of private.")
    parser.add_argument("--skip-metrics-upload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model_dir is None and args.metrics_dir is None:
        raise SystemExit("Pass --model-dir, --metrics-dir, or both.")

    if (args.write_hf_card or args.publish_to_hf) and args.model_dir is None:
        raise SystemExit("--write-hf-card and --publish-to-hf require --model-dir.")

    if args.write_hf_card:
        readme_path = write_hf_model_card(args.model_dir, args.repo_id, overwrite=args.overwrite)
        print(f"HF model card: {readme_path}")

    if args.publish_to_hf:
        if not (args.model_dir / "README.md").exists():
            readme_path = write_hf_model_card(args.model_dir, args.repo_id, overwrite=args.overwrite)
            print(f"HF model card: {readme_path}")
        publish_to_hf(
            model_dir=args.model_dir,
            repo_id=args.repo_id,
            token=args.token,
            metrics_dir=None if args.skip_metrics_upload else args.metrics_dir,
            private=not args.public,
        )
        print(f"Published model artifacts to: https://huggingface.co/{args.repo_id}")

    if args.model_dir is not None:
        model_name = args.model_zip_name or f"{args.model_dir.name}.zip"
        model_zip = zip_directory(args.model_dir, MODEL_ARTIFACTS_DIR / model_name, overwrite=args.overwrite)
        print(f"Model zip: {model_zip}")

    if args.metrics_dir is not None:
        metrics_name = args.metrics_zip_name or f"{args.metrics_dir.name}.zip"
        metrics_zip = zip_directory(args.metrics_dir, METRICS_ARTIFACTS_DIR / metrics_name, overwrite=args.overwrite)
        print(f"Metrics zip: {metrics_zip}")


if __name__ == "__main__":
    main()
