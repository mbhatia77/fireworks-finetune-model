"""Convert naver-clova-ix/cord-v1 into chat JSONL for SFT.

Writes the official train and test splits. The test file is held out and is
not referenced by train.py.

From cookbook/training:

    python data/prepare_cord_v1.py
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

from training.examples.sft.example_datasets import _cord_receipt_row

_REPO = "naver-clova-ix/cord-v1"
_SPLITS = {"train": "cord_v1_train.jsonl", "test": "cord_v1_test.jsonl"}


def _write_split(split: str, output: Path) -> int:
    dataset = load_dataset(_REPO, split=split, streaming=True)
    temporary = output.with_name(output.name + ".tmp")
    count = 0
    try:
        with temporary.open("w", encoding="utf-8") as file:
            for row in dataset:
                file.write(json.dumps(_cord_receipt_row(row), ensure_ascii=False) + "\n")
                count += 1
                if count % 50 == 0:
                    print(f"{split}: {count}", flush=True)
        if count == 0:
            raise ValueError(f"No rows downloaded for split {split!r}.")
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Wrote {count} {split} rows to {output}")
    return count


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    for split, name in _SPLITS.items():
        _write_split(split, data_dir / name)


if __name__ == "__main__":
    main()
