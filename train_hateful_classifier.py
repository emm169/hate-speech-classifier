import argparse
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import importlib
import sys 


def _ensure_numpy_core_alias() -> None:
    try:
        importlib.import_module("numpy._core")
        return
    except ModuleNotFoundError:
        pass

    np_core = importlib.import_module("numpy.core")
    sys.modules["numpy._core"] = np_core
    for submodule in ("_multiarray_umath", "multiarray", "numerictypes", "umath"):
        try:
            module = importlib.import_module(f"numpy.core.{submodule}")
        except ModuleNotFoundError:
            continue
        sys.modules[f"numpy._core.{submodule}"] = module


_ensure_numpy_core_alias()

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from gensim.models import KeyedVectors
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, Trainer, TrainingArguments, set_seed


@dataclass
class PipelineConfig:
    model_name: str
    cache_dir: str | None
    max_length: int
    batch_size: int
    num_epochs: float
    learning_rate: float
    weight_decay: float
    dropout: float
    projection_dim: int
    output_dir: str
    seed: int
    train_samples: int | None
    eval_samples: int | None
    community_vectors: str
    metric_for_best: str
    fusion_mode: str


class CommunityDataCollator:
    def __init__(self, tokenizer, pad_to_multiple_of: int | None = None) -> None:
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        community = [
            np.asarray(feature.pop("community_embedding"), dtype=np.float32)
            for feature in features
        ]
        batch = self.tokenizer.pad(
            features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        batch["community_embedding"] = torch.tensor(community, dtype=torch.float32)
        return batch


class HateSpeechClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        projection_dim: int,
        community_dim: int,
        dropout: float,
        cache_dir: str | None = None,
        fusion_mode: str = "add",
    ) -> None:
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
        self.text_encoder.requires_grad_(False)
        hidden_size = self.text_encoder.config.hidden_size

        self.text_projection = nn.Linear(hidden_size, projection_dim)
        self.community_projection = nn.Linear(community_dim, projection_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        if fusion_mode not in {"add", "concat"}:
            raise ValueError("fusion_mode must be 'add' or 'concat'.")
        self.fusion_mode = fusion_mode
        fused_dim = projection_dim if fusion_mode == "add" else projection_dim * 2
        self.classifier = nn.Linear(fused_dim, 2)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        community_embedding=None,
        labels=None,
    ) -> Dict[str, torch.Tensor]:
        if input_ids is None or attention_mask is None:
            raise ValueError("input_ids and attention_mask must be provided.")
        if community_embedding is None:
            raise ValueError("community_embedding must be provided.")

        with torch.no_grad():
            encoder_outputs = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            cls_embedding = encoder_outputs.last_hidden_state[:, 0, :]

        text_repr = self.text_projection(cls_embedding)
        community_repr = self.community_projection(community_embedding.to(text_repr.dtype))
        if self.fusion_mode == "add":
            fused_input = text_repr + community_repr
        else:
            fused_input = torch.cat((text_repr, community_repr), dim=-1)
        fused = self.activation(fused_input)
        fused = self.dropout(fused)
        logits = self.classifier(fused)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels.long())
        return {"loss": loss, "logits": logits}


def load_community_vectors(path: str) -> KeyedVectors:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Community vectors file not found: {path}")
    _ensure_numpy_core_alias()
    return KeyedVectors.load(path)


def read_split(
    path: str,
    kv: KeyedVectors,
    sample_size: int | None,
    seed: int,
) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Split parquet not found: {path}")
    df = pd.read_parquet(path)
    required = {"post_id", "title", "content", "community_id", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Columns missing from {path}: {missing}")

    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)

    df["title"] = df["title"].fillna("")
    df["content"] = df["content"].fillna("")
    df["text"] = (df["title"].str.strip() + " " + df["content"].str.strip()).str.strip()
    fallback = df["text"] == ""
    if fallback.any():
        df.loc[fallback, "text"] = (
            df.loc[fallback, "title"] + " " + df.loc[fallback, "content"]
        ).str.strip()

    community_dim = kv.vector_size
    zero_vec = np.zeros(community_dim, dtype=np.float32)

    def lookup(comm_id) -> List[float]:
        key = str(comm_id)
        if key in kv.key_to_index:
            return kv[key].astype(np.float32).tolist()
        return zero_vec.tolist()

    df["community_embedding"] = df["community_id"].apply(lookup)
    df["labels"] = df["label"].astype(int)
    return df[["post_id", "text", "community_embedding", "labels"]]


def build_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(df, preserve_index=False)


def tokenize_dataset(
    dataset: Dataset,
    tokenizer,
    max_length: int,
) -> Dataset:
    def tokenize_batch(batch: Dict[str, Iterable[str]]):
        tokens = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )
        tokens["community_embedding"] = batch["community_embedding"]
        return tokens

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text", "post_id"],
    )
    return tokenized


class MetricsVisualizer:
    def __init__(self, output_dir: str) -> None:
        self.output_dir = os.path.join(output_dir, "metric_plots")
        os.makedirs(self.output_dir, exist_ok=True)
        self.history: List[Dict[str, float]] = []

    def log(self, metrics: Dict[str, float]) -> None:
        self.history.append(metrics)
        step = len(self.history)
        steps = list(range(1, step + 1))
        fig, ax = plt.subplots(figsize=(6, 4))
        for key in metrics:
            values = [entry[key] for entry in self.history]
            ax.plot(steps, values, marker="o", label=key)
        ax.set_xlabel("Evaluation step")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", linewidth=0.5)
        ax.legend(loc="lower right")
        fig.tight_layout()
        path = os.path.join(self.output_dir, f"metrics_step_{step:03d}.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        self._log_to_wandb(path)

    @staticmethod
    def _log_to_wandb(image_path: str) -> None:
        try:
            import wandb
        except ImportError:
            return

        if wandb.run is None:
            return

        wandb.log({"metrics/curve": wandb.Image(image_path)}, commit=False)


METRICS_VISUALIZER: MetricsVisualizer | None = None


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    accuracy = accuracy_score(labels, predictions)
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
    if METRICS_VISUALIZER is not None:
        METRICS_VISUALIZER.log(metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a hateful content classifier combining BERT CLS and subreddit2vec embeddings.",
    )
    parser.add_argument(
        "--train-parquet",
        default="data/hateful/train/all_text_nodes.parquet",
        help="Training parquet file path.",
    )
    parser.add_argument(
        "--eval-parquet",
        default="data/hateful/test/all_text_nodes.parquet",
        help="Evaluation parquet file path.",
    )
    parser.add_argument(
        "--community-vectors",
        default="data/subreddit2vec/subreddit2vec_vectors_20251024_1400.kv",
        help="Path to subreddit2vec KeyedVectors.",
    )
    parser.add_argument(
        "--model-name",
        default="bert-base-uncased",
        help="Hugging Face encoder name.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Per-device batch size.",
    )
    parser.add_argument(
        "--num-epochs",
        type=float,
        default=3.0,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-4,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout applied before the classifier.",
    )
    parser.add_argument(
        "--projection-dim",
        type=int,
        default=256,
        help="Dimension for P1/P2 projections.",
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints/hateful_classifier",
        help="Directory to store checkpoints and logs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling and training.",
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=None,
        help="Optional limit on number of training samples.",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=None,
        help="Optional limit on number of evaluation samples.",
    )
    parser.add_argument(
        "--metric-for-best",
        default="f1",
        choices=["f1", "accuracy"],
        help="Metric used to pick the best checkpoint.",
    )
    parser.add_argument(
        "--fusion-mode",
        default="add",
        choices=["add", "concat"],
        help="How to combine P1 and P2 outputs before the P3 classifier.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        model_name=args.model_name,
        cache_dir=args.cache_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
        output_dir=args.output_dir,
        seed=args.seed,
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        community_vectors=args.community_vectors,
        metric_for_best=args.metric_for_best,
        fusion_mode=args.fusion_mode,
    )

    set_seed(config.seed)
    kv = load_community_vectors(config.community_vectors)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name, cache_dir=config.cache_dir
    )

    train_df = read_split(
        args.train_parquet,
        kv,
        config.train_samples,
        config.seed,
    )
    eval_df = read_split(
        args.eval_parquet,
        kv,
        config.eval_samples,
        config.seed,
    )

    train_dataset = tokenize_dataset(build_dataset(train_df), tokenizer, config.max_length)
    eval_dataset = tokenize_dataset(build_dataset(eval_df), tokenizer, config.max_length)

    community_dim = kv.vector_size
    model = HateSpeechClassifier(
        model_name=config.model_name,
        projection_dim=config.projection_dim,
        community_dim=community_dim,
        dropout=config.dropout,
        cache_dir=config.cache_dir,
        fusion_mode=config.fusion_mode,
    )

    global METRICS_VISUALIZER
    METRICS_VISUALIZER = MetricsVisualizer(config.output_dir)

    args_trainer = TrainingArguments(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.num_epochs,
        weight_decay=config.weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=config.metric_for_best,
        greater_is_better=True,
        logging_steps=50,
        save_total_limit=2,
        report_to=["wandb"],
        fp16=torch.cuda.is_available(),
        bf16=torch.cuda.is_available(),
    )

    collator = CommunityDataCollator(
        tokenizer,
        pad_to_multiple_of=8 if torch.cuda.is_available() else None,
    )

    trainer = Trainer(
        model=model,
        args=args_trainer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    print("Evaluation metrics:", metrics)


if __name__ == "__main__":
    main()
