"""Deploy the lung-cancer adapter, score the held-out patients, then delete the deployment."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fireworks import Fireworks

_DATA_DIR = Path(__file__).resolve().parent
_TEST_PATH = _DATA_DIR / "lung_cancer_test.jsonl"
_SUMMARY_PATH = _DATA_DIR / "lung_cancer_test_summary.json"
_MODEL = "accounts/manish-g-bhat-0virlo/models/lung-cancer-muse-glimmer"
_ACCOUNT = "manish-g-bhat-0virlo"
_SHAPE = "accounts/fireworks/deploymentShapes/o4yaju5l"
_FIELDS = ("subtype", "stage", "os_time", "os_event", "dfs_time", "dfs_event")


def _extract_json(text: str):
    text = text.replace("```json", "").replace("```", "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _same(pred, gold) -> bool:
    return str(pred).strip().lower() == str(gold).strip().lower()


def _wait_ready(client: Fireworks, deployment_id: str) -> None:
    for _ in range(80):
        state = str(getattr(client.deployments.get(deployment_id), "state", ""))
        print(f"deploy {deployment_id}: {state}", flush=True)
        if state.endswith("READY"):
            return
        if "FAILED" in state or state.endswith("DELETED"):
            raise RuntimeError(f"Deployment {deployment_id} entered {state}")
        time.sleep(15)
    raise TimeoutError(f"Deployment {deployment_id} did not become READY")


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    if content:
        return str(content)
    for key in ("reasoning_content", "text"):
        if message.get(key):
            return str(message[key])
    return ""


def _complete(infer_model: str, key: str, content) -> str:
    response = httpx.post(
        "https://api.fireworks.ai/inference/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": infer_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 1024,
        },
        timeout=180,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    message = choice.get("message") or {}
    text = _message_text(message)
    preview = {key: value for key, value in message.items() if not isinstance(value, (dict, list))}
    print(f"finish={choice.get('finish_reason')} message={preview}", flush=True)
    return text


def main() -> None:
    load_dotenv(_DATA_DIR.parent.parent / ".env", override=True)
    os.environ["FIREWORKS_ACCOUNT_ID"] = _ACCOUNT
    key = os.environ["FIREWORKS_API_KEY"].strip()
    rows = [json.loads(line) for line in _TEST_PATH.read_text().splitlines() if line.strip()]
    client = Fireworks()
    deployment_id = f"lung-eval-{uuid.uuid4().hex[:6]}"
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
        results = []
        for index, row in enumerate(rows, start=1):
            gold = _extract_json(row["messages"][-1]["content"]) or {}
            answer = _complete(infer_model, key, row["messages"][0]["content"])
            pred = _extract_json(answer) or {}
            fields = {name: _same(pred.get(name), gold.get(name)) for name in _FIELDS}
            results.append(
                {
                    "patient": index,
                    "gold": {name: gold.get(name) for name in _FIELDS},
                    "prediction": {name: pred.get(name) for name in _FIELDS},
                    "fields_correct": fields,
                    "all_correct": all(fields.values()),
                    "raw": answer,
                }
            )
            print(f"scored {index}/{len(rows)}", flush=True)
        summary = {
            "n": len(results),
            "all_correct": sum(item["all_correct"] for item in results),
            "field_accuracy": {
                name: sum(item["fields_correct"][name] for item in results) / len(results) for name in _FIELDS
            },
            "results": results,
        }
        _SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        client.deployments.delete(deployment_id, ignore_checks=True)
        print(f"deleted deployment {deployment_id}", flush=True)


if __name__ == "__main__":
    main()
