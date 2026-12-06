"""Receipt SFT on CORD-v1. Lung-cancer training is in lung_cancer/."""

import logging
from pathlib import Path

import training.recipes.sft_loop as sft_loop

logging.basicConfig(level=logging.INFO)

_DATA_DIR = Path(__file__).resolve().parent / "data"
# Held-out receipts live in data/cord_v1_test.jsonl and are not trained on.
_TRAIN_DATASET = _DATA_DIR / "cord_v1_train.jsonl"

if __name__ == "__main__":
    sft_loop.main(
        sft_loop.Config(
            serverless=True,
            log_path="./runs/my-tuned-model",
            base_model="accounts/fireworks/models/muse-glimmer-30b",
            tokenizer_model="meta-models/Muse-Glimmer-30B",
            dataset=str(_TRAIN_DATASET),
            output_model_id="my-tuned-model",
            epochs=1,
            learning_rate=1e-4,
            warmup_steps=10,
            lora_rank=16,
            lora_alpha=32,
            weight_decay=0.01,
            batch_size=32,
            max_seq_len=65536,
            dcp_save_interval=20,  # resumable checkpoint every 20 steps
        )
    )