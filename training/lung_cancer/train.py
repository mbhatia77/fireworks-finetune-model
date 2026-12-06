"""Lung-cancer SFT. Receipt training stays in ../train.py and ../data."""

import logging
from pathlib import Path

import training.recipes.sft_loop as sft_loop

logging.basicConfig(level=logging.INFO)

_ROOT = Path(__file__).resolve().parent
_TRAIN_DATASET = _ROOT / "data" / "lung_cancer_train.jsonl"

if __name__ == "__main__":
    sft_loop.main(
        sft_loop.Config(
            serverless=True,
            log_path=str(_ROOT / "runs" / "lung-cancer"),
            base_model="accounts/fireworks/models/muse-glimmer-30b",
            tokenizer_model="meta-models/Muse-Glimmer-30B",
            dataset=str(_TRAIN_DATASET),
            output_model_id="lung-cancer-muse-glimmer",
            epochs=1,
            learning_rate=1e-4,
            warmup_steps=10,
            lora_rank=16,
            lora_alpha=32,
            weight_decay=0.01,
            batch_size=32,
            max_seq_len=65536,
            dcp_save_interval=20,
        )
    )
