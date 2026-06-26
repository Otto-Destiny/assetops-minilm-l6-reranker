from __future__ import annotations

import argparse
import json
from pathlib import Path

from assetops_reranker.artifacts import prepare_output_dir, timestamped_dir, write_json, write_metric_frames
from assetops_reranker.config import DEFAULT_BASE_MODEL, RerankerConfig
from assetops_reranker.data import build_reranker_data, find_assetops_root
from assetops_reranker.evaluation import compare_overall_metrics, evaluate_groups, rerank_candidates, safe_stage_name
from assetops_reranker.modeling import configure_runtime, get_device, load_sequence_classifier, load_tokenizer
from assetops_reranker.paths import METRICS_ARTIFACTS_DIR, METRICS_RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an AssetOpsBench reranker and write CSV metrics.")
    parser.add_argument("--assetops-root", type=Path, default=None, help="Repo/data root containing data/.")
    parser.add_argument("--model-path", default=DEFAULT_BASE_MODEL, help="Fine-tuned model path or Hugging Face model id.")
    parser.add_argument("--model-stage", default=None, help="Label prefix used for metric CSVs.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base model id for --compare-with-base.")
    parser.add_argument("--compare-with-base", action="store_true", help="Also evaluate the base model and write a comparison CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Metrics directory under artifacts/metrics.")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--test-size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing files in the selected output directory.")
    parser.add_argument("--query", default=None, help="Run single-query reranking instead of grouped evaluation.")
    parser.add_argument("--candidate", action="append", default=None, help="Candidate text for --query. Pass multiple times.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output-json", type=Path, default=None, help="Optional single-query JSON output under artifacts/metrics.")
    return parser.parse_args()


def evaluate_one(model_path: str, model_stage: str, data, config: RerankerConfig, batch_size: int, device: str):
    tokenizer = load_tokenizer(model_path)
    model = load_sequence_classifier(model_path)

    mcq_df, mcq_overall, mcq_by_source = evaluate_groups(
        model,
        tokenizer,
        data.mcq_test_groups,
        f"{model_stage}_mcq_test",
        config.max_length,
        device,
        batch_size,
    )
    workflow_df, workflow_overall, workflow_by_source = evaluate_groups(
        model,
        tokenizer,
        data.workflow_test_groups,
        f"{model_stage}_workflow_test",
        config.max_length,
        device,
        batch_size,
    )

    import pandas as pd

    overall = pd.concat([mcq_overall, workflow_overall], ignore_index=True)
    by_source = pd.concat([mcq_by_source, workflow_by_source], ignore_index=True)
    return mcq_df, workflow_df, overall, by_source


def main() -> None:
    args = parse_args()
    config = RerankerConfig(max_length=args.max_length, test_size=args.test_size, seed=args.seed)
    configure_runtime(config.seed)

    if args.query is not None:
        if not args.candidate:
            raise SystemExit("--query requires at least one --candidate.")
        device = get_device()
        tokenizer = load_tokenizer(args.model_path)
        model = load_sequence_classifier(args.model_path)
        model.to(device)
        ranked = rerank_candidates(
            model,
            tokenizer,
            args.query,
            args.candidate,
            config.max_length,
            device,
            args.top_k,
            args.batch_size,
        )
        payload = {
            "model_path": args.model_path,
            "query": args.query,
            "ranked": [
                {"rank": i, "candidate": candidate, "score": score}
                for i, (candidate, score) in enumerate(ranked, 1)
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        output_path = args.output_json or timestamped_dir(METRICS_ARTIFACTS_DIR / "rerank_examples", "rerank") / "ranking.json"
        written = write_json(output_path, payload, overwrite=args.overwrite)
        print(f"Saved ranking JSON to: {written}")
        return

    assetops_root = args.assetops_root.resolve() if args.assetops_root else find_assetops_root()
    data = build_reranker_data(assetops_root, config)

    output_dir = args.output_dir or timestamped_dir(METRICS_RUNS_DIR, "reranker-eval")
    output_dir = prepare_output_dir(output_dir, overwrite=args.overwrite)

    device = get_device()
    model_stage = safe_stage_name(args.model_stage or args.model_path)
    metric_frames = {}

    if args.compare_with_base:
        base_stage = safe_stage_name("base_model")
        base_mcq_df, base_workflow_df, base_overall, base_by_source = evaluate_one(
            args.base_model,
            base_stage,
            data,
            config,
            args.batch_size,
            device,
        )
        metric_frames.update(
            {
                f"{base_stage}_mcq_group_metrics.csv": base_mcq_df,
                f"{base_stage}_workflow_group_metrics.csv": base_workflow_df,
                f"{base_stage}_overall_metrics.csv": base_overall,
                f"{base_stage}_metrics_by_source.csv": base_by_source,
            }
        )

        mcq_df, workflow_df, overall, by_source = evaluate_one(
            args.model_path,
            model_stage,
            data,
            config,
            args.batch_size,
            device,
        )
        comparison = compare_overall_metrics(base_overall, overall, model_stage)
        metric_frames[f"base_vs_{model_stage}_overall_comparison.csv"] = comparison
    else:
        mcq_df, workflow_df, overall, by_source = evaluate_one(
            args.model_path,
            model_stage,
            data,
            config,
            args.batch_size,
            device,
        )

    metric_frames.update(
        {
            f"{model_stage}_mcq_group_metrics.csv": mcq_df,
            f"{model_stage}_workflow_group_metrics.csv": workflow_df,
            f"{model_stage}_overall_metrics.csv": overall,
            f"{model_stage}_metrics_by_source.csv": by_source,
        }
    )

    written = write_metric_frames(output_dir, metric_frames, overwrite=args.overwrite)
    write_json(
        output_dir / "evaluation_config.json",
        {
            "assetops_root": str(assetops_root),
            "model_path": args.model_path,
            "model_stage": model_stage,
            "base_model": args.base_model,
            "compare_with_base": args.compare_with_base,
            "device": device,
            "config": config.to_dict(),
            "data_summary": data.summary,
            "written_files": {name: str(path) for name, path in written.items()},
        },
        overwrite=args.overwrite,
    )

    print(f"Saved evaluation metrics to: {output_dir}")
    for path in sorted(written.values()):
        print(f"- {path.name}")


if __name__ == "__main__":
    main()
