from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


DEFAULT_BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


@dataclass(frozen=True)
class RerankerConfig:
    base_model: str = DEFAULT_BASE_MODEL
    max_length: int = 256
    test_size: float = 0.10
    seed: int = 42
    num_epochs: float = 2.0
    train_batch_size: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    negatives_per_workflow_query: int = 4
    eval_workflow_negatives: int = 9
    max_train_pairs: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)

