"""Deploy the tuned receipt adapter, read the two sample photos, then delete the deployment."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fireworks import Fireworks
from PIL import Image

_DATA_DIR = Path(__file__).resolve().parent
_MODEL = "accounts/manish-g-bhat-0virlo/models/my-tuned-model"
_ACCOUNT = "manish-g-bhat-0virlo"
_SHAPE = "accounts/fireworks/deploymentShapes/o4yaju5l"
_INSTRUCTION = (
    "Extract the receipt as a JSON object. Include the menu line items "
    "(name, quantity, unit price), plus subtotal, tax, and total when present. "
    "Respond with only the JSON object."
)
_SAMPLES = ("my-receipt.jpeg", "my-receipt2.jpeg")


def _jpeg_data_uri(path: Path) -> str:
    converted = path.with_suffix(".converted.jpg")
    subprocess.run(
        ["sips", "-s", "format", "jpeg", str(path), "--out", str(converted)],
        check=True,
        capture_output=True,
    )
    image = Image.open(converted).convert("RGB")
    width, height = image.size
    scale = 1024 / max(width, height)
    if scale < 1:
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    converted.unlink(missing_ok=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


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


def _complete(infer_model: str, key: str, data_uri: str) -> str:
    response = httpx.post(
        "https://api.fireworks.ai/inference/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": infer_model,
            "temperature": 0,
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": _INSTRUCTION},
                    ],
                }
            ],
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""


def main() -> None:
    load_dotenv(_DATA_DIR.parent / ".env", override=True)
    os.environ["FIREWORKS_ACCOUNT_ID"] = _ACCOUNT
    key = os.environ["FIREWORKS_API_KEY"].strip()
    images = {name: _jpeg_data_uri(_DATA_DIR / name) for name in _SAMPLES}
    client = Fireworks()
    deployment_id = f"cord-sample-{uuid.uuid4().hex[:6]}"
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
        results = {name: _complete(infer_model, key, uri) for name, uri in images.items()}
        out = _DATA_DIR / "my_receipt_results.json"
        out.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2), flush=True)
    finally:
        client.deployments.delete(deployment_id, ignore_checks=True)
        print(f"deleted deployment {deployment_id}", flush=True)


if __name__ == "__main__":
    main()
