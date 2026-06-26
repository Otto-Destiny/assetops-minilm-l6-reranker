from __future__ import annotations

import argparse
from pathlib import Path

from assetops_reranker.artifacts import prepare_output_dir, timestamped_dir, write_json
from assetops_reranker.config import DEFAULT_BASE_MODEL, RerankerConfig
from assetops_reranker.data import build_reranker_data, find_assetops_root
from assetops_reranker.modeling import (
    build_trainer,
    configure_runtime,
    load_sequence_classifier,
    load_tokenizer,
    pairs_to_hf_dataset,
)
from assetops_reranker.paths import MODEL_RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AssetOpsBench MiniLM reranker from the notebook flow.")
    parser.add_argument("--assetops-root", type=Path, default=None, help="Repo/data root containing data/.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=None, help="Model output directory under artifacts/model.")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--test-size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-epochs", type=float, default=2.0)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--negatives-per-workflow-query", type=int, default=4)
    parser.add_argument("--eval-workflow-negatives", type=int, default=9)
    parser.add_argument("--max-train-pairs", type=int, default=None, help="Optional cap for smoke training.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RerankerConfig(
        base_model=args.base_model,
        max_length=args.max_length,
        test_size=args.test_size,
        seed=args.seed,
        num_epochs=args.num_epochs,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        negatives_per_workflow_query=args.negatives_per_workflow_query,
        eval_workflow_negatives=args.eval_workflow_negatives,
        max_train_pairs=args.max_train_pairs,
    )

    configure_runtime(config.seed)
    assetops_root = args.assetops_root.resolve() if args.assetops_root else find_assetops_root()
    output_dir = args.output_dir or timestamped_dir(MODEL_RUNS_DIR, "astris-assetops-minilm-l6-reranker")
    output_dir = prepare_output_dir(output_dir, overwrite=args.overwrite)

    data = build_reranker_data(assetops_root, config)
    write_json(
        output_dir / "training_config.json",
        {
            "assetops_root": str(assetops_root),
            "output_dir": str(output_dir),
            "config": config.to_dict(),
            "data_summary": data.summary,
        },
        overwrite=args.overwrite,
    )

    tokenizer = load_tokenizer(config.base_model)
    train_dataset = pairs_to_hf_dataset(data.train_pairs, tokenizer, config.max_length)
    eval_dataset = pairs_to_hf_dataset(data.eval_pairs, tokenizer, config.max_length)
    model = load_sequence_classifier(config.base_model)
    trainer = build_trainer(model, tokenizer, config, output_dir, train_dataset, eval_dataset)

    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved reranker to: {output_dir}")


if __name__ == "__main__":
    main()

