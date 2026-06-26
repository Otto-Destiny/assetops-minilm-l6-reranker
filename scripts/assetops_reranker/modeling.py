from __future__ import annotations

import inspect
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .config import RerankerConfig


def configure_runtime(seed: int) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model_name_or_path: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.sep_token
    return tokenizer


def load_sequence_classifier(model_name_or_path: str, num_labels: int = 1):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
    )


def pairs_to_hf_dataset(pairs: List[Mapping[str, Any]], tokenizer: Any, max_length: int):
    import pandas as pd
    from datasets import Dataset

    dataset = Dataset.from_pandas(pd.DataFrame(pairs), preserve_index=False)

    def tokenize_batch(batch: Mapping[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["query"],
            batch["doc"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    remove_columns = [column for column in ["query", "doc", "group_id", "source"] if column in dataset.column_names]
    dataset = dataset.map(tokenize_batch, batched=True, remove_columns=remove_columns)
    if "label" in dataset.column_names:
        dataset = dataset.rename_column("label", "labels")
    return dataset


def make_binary_reranker_trainer_class():
    import torch.nn as nn
    from transformers import Trainer

    class BinaryRerankerTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels").float()
            outputs = model(**inputs)
            logits = outputs.logits.squeeze(-1)
            loss = nn.BCEWithLogitsLoss()(logits, labels)
            return (loss, outputs) if return_outputs else loss

    return BinaryRerankerTrainer


def build_training_arguments(config: RerankerConfig, output_dir: Path, train_dataset_len: int):
    import torch
    from transformers import TrainingArguments

    train_steps_per_epoch = math.ceil(train_dataset_len / config.train_batch_size)
    warmup_steps = max(10, int(0.05 * train_steps_per_epoch * config.num_epochs))

    args_kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": config.num_epochs,
        "per_device_train_batch_size": config.train_batch_size,
        "per_device_eval_batch_size": config.eval_batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_steps": warmup_steps,
        "logging_steps": 50,
        "save_steps": 500,
        "save_total_limit": 2,
        "fp16": torch.cuda.is_available(),
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
    }

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in ta_params:
        args_kwargs["eval_strategy"] = "steps"
    else:
        args_kwargs["evaluation_strategy"] = "steps"

    return TrainingArguments(**args_kwargs)


def build_trainer(
    model: Any,
    tokenizer: Any,
    config: RerankerConfig,
    output_dir: Path,
    train_dataset: Any,
    eval_dataset: Optional[Any],
):
    from transformers import DataCollatorWithPadding, Trainer

    training_args = build_training_arguments(config, output_dir, len(train_dataset))
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
    }

    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer_class = make_binary_reranker_trainer_class()
    return trainer_class(**trainer_kwargs)

