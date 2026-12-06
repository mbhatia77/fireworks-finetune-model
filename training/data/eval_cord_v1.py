"""Score the tuned CORD-v1 adapter on the held-out test receipts.

Deploys the model, runs the 100-row test file, writes a summary, then deletes
the deployment. The headline score is mean JSON leaf F1, the same metric as
the CORD receipt case study.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fireworks import Fireworks

_DATA_DIR = Path(__file__).resolve().parent
_TEST_PATH = _DATA_DIR / "cord_v1_test.jsonl"
_SUMMARY_PATH = _DATA_DIR / "cord_v1_test_summary.json"
_PREDICTIONS_PATH = _DATA_DIR / "cord_v1_test_predictions.jsonl"
_MODEL = "accounts/manish-g-bhat-0virlo/models/my-tuned-model"
_ACCOUNT = "manish-g-bhat-0virlo"
_SHAPE = "accounts/fireworks/deploymentShapes/o4yaju5l"
_MAX_TOKENS = 1024


def _extract_json(text: str):
    text = text.replace("```json", "").replace("```", "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _norm(value) -> str:
    return re.sub(r"[,\s$]", "", str(value).lower().strip())


def _leaf_pairs(obj, key=None, out=None):
    out = set() if out is None else out
    if isinstance(obj, dict):
        for child_key, child in obj.items():
            _leaf_pairs(child, child_key, out)
    elif isinstance(obj, list):
        for child in obj:
            _leaf_pairs(child, key, out)
    elif obj is not None and str(obj).strip() != "":
        out.add((str(key), _norm(obj)))
    return out


def _receipt_f1(pred_text: str, gold_text: str) -> tuple[float, bool]:
    pred = _extract_json(pred_text)
    if pred is None:
        return 0.0, False
    try:
        gold = json.loads(gold_text)
    except json.JSONDecodeError:
        gold = {}
    gold_pairs, pred_pairs = _leaf_pairs(gold), _leaf_pairs(pred)
    if not gold_pairs:
        return (1.0 if not pred_pairs else 0.0), True
    overlap = len(gold_pairs & pred_pairs)
    precision = overlap / len(pred_pairs) if pred_pairs else 0.0
    recall = overlap / len(gold_pairs)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return f1, True


def _wait_ready(client: Fireworks, deployment_id: str) -> None:
    for attempt in range(80):
        dep = client.deployments.get(deployment_id)
        state = str(getattr(dep, "state", ""))
        print(f"deploy {deployment_id}: {state}", flush=True)
        if state.endswith("READY"):
            return
        if "FAILED" in state or state.endswith("DELETED"):
            raise RuntimeError(f"Deployment {deployment_id} entered {state}")
        time.sleep(15)
    raise TimeoutError(f"Deployment {deployment_id} did not become READY")


def _complete(infer_model: str, key: str, content) -> str:
    response = httpx.post(
        "https://api.fireworks.ai/inference/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": infer_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": _MAX_TOKENS,
        },
        timeout=180,
    )
    response.raise_for_status()
    body = response.json()
    return body["choices"][0]["message"]["content"] or ""


def main() -> None:
    load_dotenv(_DATA_DIR.parent / ".env", override=True)
    os.environ["FIREWORKS_ACCOUNT_ID"] = _ACCOUNT
    key = os.environ["FIREWORKS_API_KEY"].strip()
    rows = [json.loads(line) for line in _TEST_PATH.read_text().splitlines() if line.strip()]
    client = Fireworks()
    deployment_id = f"cord-v1-eval-{uuid.uuid4().hex[:6]}"
    client.deployments.create(
        base_model=_MODEL,
        deployment_id=deployment_id,
        deployment_shape=_SHAPE,
        min_replica_count=1,
        max_replica_count=1,
    )
    infer_model = f"accounts/{_ACCOUNT}/deployments/{deployment_id}"
    try:
        _wait_ready(client, deployment_id)
        # Warm one request so the first scored call is not a cold start.
        _complete(infer_model, key, rows[0]["messages"][0]["content"])

        def score(index: int, row: dict) -> dict:
            gold = row["messages"][-1]["content"]
            answer = _complete(infer_model, key, row["messages"][0]["content"])
            f1, valid = _receipt_f1(answer, gold)
            return {"index": index, "json_f1": f1, "valid_json": valid, "answer": answer, "gold": gold}

        results = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(score, i, row) for i, row in enumerate(rows)]
            for done, future in enumerate(futures, start=1):
                results.append(future.result())
                if done % 10 == 0 or done == len(futures):
                    print(f"scored {done}/{len(futures)}", flush=True)
        results.sort(key=lambda item: item["index"])
        mean_f1 = sum(item["json_f1"] for item in results) / len(results)
        exact = 0
        for item in results:
            pred = _extract_json(item["answer"])
            gold = _extract_json(item["gold"])
            item["exact_json"] = pred is not None and _leaf_pairs(pred) == _leaf_pairs(gold)
            exact += item["exact_json"]
        summary = {
            "n": len(results),
            "mean_json_f1": mean_f1,
            "exact_leaf_match": exact / len(results),
            "valid_json_rate": sum(item["valid_json"] for item in results) / len(results),
            "deployment_id": deployment_id,
            "model": _MODEL,
        }
        _SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
        with _PREDICTIONS_PATH.open("w") as handle:
            for item in results:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        client.deployments.delete(deployment_id, ignore_checks=True)
        print(f"deleted deployment {deployment_id}", flush=True)


if __name__ == "__main__":
    main()
