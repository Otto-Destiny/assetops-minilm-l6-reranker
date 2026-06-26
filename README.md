<p align="center">
  <strong>TECH STACK</strong><br>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black">
  <img alt="Datasets" src="https://img.shields.io/badge/HF%20Datasets-AssetOpsBench-FFB000?style=for-the-badge">
  <img alt="Industrial AI" src="https://img.shields.io/badge/Industrial%20AI-Predictive%20Maintenance-0F766E?style=for-the-badge">
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-111827?style=for-the-badge">
</p>

<p align="center">
  <img alt="Cross Encoder" src="https://img.shields.io/badge/Model-Cross--Encoder-2563EB?style=flat-square">
  <img alt="MiniLM" src="https://img.shields.io/badge/Base-MiniLM--L6-7C3AED?style=flat-square">
  <img alt="Reranking" src="https://img.shields.io/badge/Task-Evidence%20Reranking-16A34A?style=flat-square">
  <img alt="Metrics" src="https://img.shields.io/badge/Metrics-Accuracy%20%7C%20F1%20%7C%20MRR%20%7C%20nDCG-EA580C?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/Data%20License-Apache--2.0-111827?style=flat-square">
</p>

# ASTRIS MiniLM-L6 AssetOps Reranker

<p align="center">
  <strong>Author: Destiny Otto</strong><br>
  <em>Industrial AI, predictive-maintenance retrieval, and evidence-grounded maintenance reasoning</em>
</p>

**A compact cross-encoder reranker for industrial maintenance evidence selection, fine-tuned from `cross-encoder/ms-marco-MiniLM-L6-v2` and published on Hugging Face.**

Model: [DestinyOtto/astris-minilm-l6-assetops-reranker](https://huggingface.co/DestinyOtto/astris-minilm-l6-assetops-reranker)

## Abstract

Industrial maintenance agents fail quietly when retrieval is only approximately relevant. A vector search result can sound plausible while surfacing the wrong sensor, failure mode, SOP fragment, RCA clue, or workflow action. This project trains a lightweight ASTRIS reranker to solve that narrower but critical problem: given an engineer query and a candidate piece of maintenance evidence, estimate whether that candidate should be promoted before downstream reasoning.

The model is not the local Qwen QLoRA LLM used elsewhere in ASTRIS. It is a separate evidence-ranking layer. Its job is to improve what the reasoning agent sees before it answers. The reranker reads query-candidate pairs jointly, making it more precise than embedding similarity alone for maintenance retrieval, failure/sensor mapping, diagnostic-hypothesis ordering, and workflow-evidence selection.

## Research Contribution

This repository turns selected clean examples from `ibm-research/AssetOpsBench` into a reproducible industrial reranking workflow:

- Converts maintenance QA and workflow data into clean instruction-style artifacts for auditability.
- Constructs supervised positive/negative query-candidate pairs for cross-encoder reranking.
- Evaluates with grouped ranking metrics rather than ordinary row-level classification.
- Compares the fine-tuned model against the raw base model on the same held-out groups.
- Packages model artifacts, corrected metrics, Hugging Face metadata, and reusable scripts.

The central result is substantial improvement on the difficult failure/sensor ranking task: **top-1 accuracy improves from `35.10%` to `79.73%`, a `+127.15%` relative gain**.

## System Role

ASTRIS can use this model as a second-stage reranker after vector or graph retrieval:

1. Retrieve candidate passages, sensors, failure modes, SOPs, RCA notes, or workflow snippets.
2. Score each `(query, candidate)` pair with the reranker.
3. Sort candidates by relevance score.
4. Send only the best evidence to the downstream maintenance agent or LLM.

This design improves grounding. It increases the probability that the final recommendation is based on the right asset context, sensor evidence, fault mode, and operational procedure.

## Data Provenance

The source data is a clean local copy of **AssetOpsBench**, the IBM Research benchmark released as `ibm-research/AssetOpsBench` and documented locally in `docs/source_README.md` and `docs/dataset_card.md`. AssetOpsBench is designed for evaluating LLMs and multi-agent systems in industrial operations, especially the intersection of sensor interpretation, maintenance logic, task automation, and Prognostics and Health Management (PHM).

The dataset is published under the Apache 2.0 license. Its documented task categories include question answering and time-series forecasting, with tags such as `Industry`, `PHM`, `Predictive-Maintenance`, `Asset-Management`, `tool-learning`, `task-automation`, `LLM`, and `Multi-Agent`. The local source README describes configurations for scenario prompts, compressor and hydraulic-pump asset tasks, rule-logic tasks, failure-mode/sensor mapping, and PHM workflows.

For this reranker, AssetOpsBench is used as a domain-specific relevance laboratory: each question, answer option, workflow description, sensor relation, and maintenance scenario becomes evidence that can be ranked. This makes the dataset a strong fit for ASTRIS because it covers the exact objects a maintenance agent must prioritize: assets, sensors, failure events, diagnostic hypotheses, work-order logic, and operational workflows.

The selected training/evaluation sources are:

- `data/failuresensoriq_standard/all.jsonl`
- `data/failuresensoriq_standard/all_multi_answers.jsonl`
- `data/task/failure_mapping_senarios.jsonl`
- `data/task/phm_utterance.jsonl`
- `data/task/rule_monitoring_scenarios.jsonl`
- `data/asset/compressor_utterance.jsonl`
- `data/asset/hydrolicpump_utterance.jsonl`

The perturbed AssetOpsBench files are kept in the repository for reference, but were not used for this fine-tuning run. The original dataset documentation is preserved in `docs/source_README.md` and `docs/dataset_card.md`.

## Data Cleaning And Conversion

The cleaning path is intentionally conservative. The goal is not to invent new maintenance facts; it is to preserve AssetOpsBench semantics while reshaping them into forms useful for training and evaluation.

`scripts/convert_assetops_selected.py` performs two jobs:

- `--audit`: scans every `data/**/*.jsonl` file, reports row counts, keys, and preview rows.
- default conversion: creates SFT-style JSONL files in `processed_data/`.

The conversion process:

- Reads JSONL rows with UTF-8 handling.
- Builds MCQ prompts by preserving the original question, option IDs, and option text.
- Builds MCQ answers only from marked `correct` options.
- Builds workflow answers from structured maintenance fields such as `entity`, `category`, `failure_event`, `relevant_sensors`, `hint`, and `characteristic_form`.
- Adds a consistent ASTRIS system prompt focused on predictive maintenance, anomaly detection, RUL analysis, failure-mode reasoning, sensor interpretation, diagnostics, and planning.
- Deduplicates examples using `(task_type, user_text, assistant_text)` keys.
- Writes both full and balanced SFT files:
  - `processed_data/assetops_clean_full_sft.jsonl`
  - `processed_data/assetops_clean_balanced_sft.jsonl`

These SFT files are useful as clean assistant-style artifacts. The reranker itself is trained from query-candidate pairs generated from the same selected AssetOpsBench sources.

## Reranker Pair Construction

The reranker training flow uses grouped relevance supervision:

- MCQ rows become ranking groups. The question is the query, each option becomes a candidate document, and `correct` flags become binary relevance labels.
- Workflow rows become positive workflow documents from the row's structured maintenance fields.
- Workflow negatives are sampled from other workflow documents so the model learns discrimination, not memorization.
- A deterministic seed (`42`) controls splitting, shuffling, and negative sampling.
- Held-out evaluation keeps the grouped structure intact, so a question is judged by whether the right candidate rises to the top.

This is the key distinction: the objective is not to answer directly. The objective is to rank evidence so that the answerer receives the best material.

## Model And Training

| Item | Value |
|---|---|
| Base model | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Architecture | Hugging Face `AutoModelForSequenceClassification` |
| Labels | `num_labels=1` |
| Loss | `BCEWithLogitsLoss` |
| Max sequence length | `256` |
| Epochs | `2` |
| Train batch size | `8` |
| Eval batch size | `16` |
| Learning rate | `2e-5` |
| Weight decay | `0.01` |
| Default output | `artifacts/model/` or `artifacts/model/runs/` |

The full notebook with outputs is preserved at `notebooks/assetops_reranker_training.ipynb`. The reusable training path is exposed through `scripts/train_reranker.py`.

## Evaluation Protocol

The corrected evaluation compares two separately loaded models:

1. Raw base model: `cross-encoder/ms-marco-MiniLM-L6-v2`
2. Fine-tuned ASTRIS reranker

This avoids the common mistake of evaluating the same fine-tuned model twice and calling it a baseline comparison.

Evaluation uses held-out grouped ranking:

- MCQ ranking groups: `829`
- Workflow ranking groups: `31`
- Metrics: top-1 accuracy, exact match@k, precision@k, recall@k, F1@k, MRR, and nDCG@k

Saved metric artifacts are in `artifacts/metrics/`.

## Results

The charts below compare the raw base reranker against the fine-tuned ASTRIS reranker on six core held-out ranking metrics.

![MCQ Top-1 Accuracy bar chart](docs/assets/mcq_top1_accuracy.svg)

![MCQ Exact Match at K bar chart](docs/assets/mcq_exact_match_at_k.svg)

![MCQ F1 at K bar chart](docs/assets/mcq_f1_at_k.svg)

![MCQ MRR bar chart](docs/assets/mcq_mrr.svg)

![MCQ nDCG at K bar chart](docs/assets/mcq_ndcg_at_k.svg)

![Workflow Top-1 Accuracy bar chart](docs/assets/workflow_top1_accuracy.svg)

The detailed tables below include the complete metric set. Bars are normalized to 20 ticks. Longer is better.

### Failure/Sensor MCQ Ranking

| Metric | Raw base | Fine-tuned | Absolute gain | Relative gain | Bar |
|---|---:|---:|---:|---:|---|
| Top-1 accuracy | 35.10% | 79.73% | +44.63 pts | +127.15% | base `[#######-------------]` fine `[################----]` |
| Exact match@k | 15.32% | 67.55% | +52.23 pts | +340.94% | base `[###-----------------]` fine `[##############------]` |
| Precision@k | 34.50% | 76.42% | +41.92 pts | +121.50% | base `[#######-------------]` fine `[###############-----]` |
| Recall@k | 34.50% | 76.42% | +41.92 pts | +121.50% | base `[#######-------------]` fine `[###############-----]` |
| F1@k | 34.50% | 76.42% | +41.92 pts | +121.50% | base `[#######-------------]` fine `[###############-----]` |
| MRR | 59.79% | 87.88% | +28.08 pts | +46.96% | base `[############--------]` fine `[##################--]` |
| nDCG@k | 34.64% | 77.17% | +42.53 pts | +122.80% | base `[#######-------------]` fine `[###############-----]` |

### Workflow Ranking

| Metric | Raw base | Fine-tuned | Absolute gain | Relative gain | Bar |
|---|---:|---:|---:|---:|---|
| Top-1 accuracy | 96.77% | 100.00% | +3.23 pts | +3.33% | base `[###################-]` fine `[####################]` |
| Exact match@k | 96.77% | 100.00% | +3.23 pts | +3.33% | base `[###################-]` fine `[####################]` |
| Precision@k | 96.77% | 100.00% | +3.23 pts | +3.33% | base `[###################-]` fine `[####################]` |
| Recall@k | 96.77% | 100.00% | +3.23 pts | +3.33% | base `[###################-]` fine `[####################]` |
| F1@k | 96.77% | 100.00% | +3.23 pts | +3.33% | base `[###################-]` fine `[####################]` |
| MRR | 98.39% | 100.00% | +1.61 pts | +1.64% | base `[####################]` fine `[####################]` |
| nDCG@k | 96.77% | 100.00% | +3.23 pts | +3.33% | base `[###################-]` fine `[####################]` |

## Interpretation

The MCQ results show the value of domain adaptation. The raw MiniLM cross-encoder has general passage-ranking ability, but failure/sensor questions require maintenance-specific distinctions: current vs voltage, compressor stall vs valve fault, sensor relevance vs plausible asset vocabulary. Fine-tuning moves the model from broad semantic matching toward operational relevance.

Workflow ranking starts high because the structured workflow candidates are comparatively easier: the positive document often shares explicit task, asset, and workflow language with the query. The fine-tuned model still improves the residual error, reaching perfect performance on this held-out workflow split.

The most important scientific point is that the evaluation is grouped. A high score means the model ranked the correct evidence above competing candidates for the same query. That is the behavior needed in retrieval-augmented maintenance systems.

## Repository Layout

| Path | Purpose |
|---|---|
| `notebooks/assetops_reranker_training.ipynb` | Preserved notebook with training, corrected evaluation, packaging, and Hugging Face upload cells. |
| `dataset.py` | Hugging Face dataset loader for the local AssetOpsBench layout. |
| `scripts/assetops_reranker/` | Shared data, modeling, evaluation, artifact, and path utilities. |
| `scripts/convert_assetops_selected.py` | Audits JSONL files and creates clean SFT JSONL artifacts. |
| `scripts/train_reranker.py` | Modular training entrypoint. |
| `scripts/evaluate_reranker.py` | Grouped evaluation and one-query reranking entrypoint. |
| `scripts/package_reranker_artifacts.py` | Packaging, HF model-card writing, and optional HF upload. |
| `artifacts/model/` | Local trained reranker files. |
| `artifacts/metrics/` | Corrected raw-vs-fine-tuned metric CSVs. |
| `docs/hf_model_card_metadata.yaml` | Hugging Face model-card metadata mirror. |
| `requirements.txt` | Python dependencies. |
| `LICENSE` | Apache License 2.0 for this repository. |

All modular scripts refuse to overwrite existing outputs unless `--overwrite` is passed.

## Reproduce Key Steps

Install dependencies:

```bash
pip install -r requirements.txt
```

Audit source JSONL files:

```bash
python scripts/convert_assetops_selected.py --audit
```

Create clean SFT artifacts:

```bash
python scripts/convert_assetops_selected.py --overwrite
```

Train a reranker:

```bash
python scripts/train_reranker.py
```

Evaluate a trained model against the base model:

```bash
python scripts/evaluate_reranker.py --model-path artifacts/model --compare-with-base
```

Rerank one query:

```bash
python scripts/evaluate_reranker.py \
  --model-path artifacts/model \
  --query "For compressor, what failure modes are linked to abnormal speed?" \
  --candidate "compressor stall" \
  --candidate "cooling system fault" \
  --candidate "valve fault"
```

Write a Hugging Face model card or publish artifacts:

```bash
python scripts/package_reranker_artifacts.py --model-dir artifacts/model --write-hf-card
```

```bash
python scripts/package_reranker_artifacts.py \
  --model-dir artifacts/model \
  --metrics-dir artifacts/metrics \
  --publish-to-hf \
  --repo-id DestinyOtto/astris-minilm-l6-assetops-reranker
```

## Limitations

This model is a reranker, not a full maintenance decision system. It does not calculate RUL, inspect raw time-series signals, replace certified maintenance judgment, or guarantee safety-critical correctness. It scores the relevance of text candidates so that a downstream ASTRIS agent can reason over better evidence.

The reported workflow split is small (`31` held-out groups), so workflow perfection should be read as a strong local result rather than a universal claim. The MCQ split is larger and more discriminative for failure/sensor relevance.

## License

This repository is released under the Apache License 2.0. See [LICENSE](LICENSE).

## Citation

If this project or its data-derived training setup is useful, cite the original AssetOpsBench work:

```bibtex
@misc{patel2025assetopsbenchbenchmarkingaiagents,
  title={AssetOpsBench: Benchmarking AI Agents for Task Automation in Industrial Asset Operations and Maintenance},
  author={Dhaval Patel and Shuxin Lin and James Rayfield and Nianjun Zhou and Roman Vaculin and Natalia Martinez and Fearghal O'donncha and Jayant Kalagnanam},
  year={2025},
  eprint={2506.03828},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2506.03828}
}
```
