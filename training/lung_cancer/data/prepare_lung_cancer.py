"""Build chat JSONL for the lung-cancer SFT run.

Downloads the gated CT archive from
FangDai/Multimodal_Lung_Cancer_Dataset-CT-Mask-Clinical, keeps one row per
patient, and writes train and test files in this folder. Patients are split
as whole cases so slices from one person are not in both files.

Accept the dataset terms on Hugging Face, then from cookbook/training:

    export HF_TOKEN=hf_...
    .venv/bin/python lung_cancer/data/prepare_lung_cancer.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from PIL import Image

_REPO = "FangDai/Multimodal_Lung_Cancer_Dataset-CT-Mask-Clinical"
_ARCHIVE = "NSCLC_Lung_CT_Clinical.rar"
_MAX_SLICES = 4
_INSTRUCTION = (
    "These chest CT slices are one patient's scan, for research labeling only, "
    "not a medical diagnosis. Using the slices and the clinical notes, respond "
    "with only a JSON object with keys subtype, stage, os_time, os_event, "
    "dfs_time, and dfs_event. subtype is LUAD or LUSC. os_event and dfs_event "
    "are 0 or 1. os_time and dfs_time are the spreadsheet survival times."
)


def _jpeg_data_uri(path: Path) -> str:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    scale = 1024 / max(width, height)
    if scale < 1:
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xlsx_rows(path: Path) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as book:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
            for item in root.iter():
                if _local(item.tag) == "si":
                    shared.append("".join(node.text or "" for node in item.iter() if _local(node.tag) == "t"))
        sheet_name = next(name for name in book.namelist() if name.startswith("xl/worksheets/sheet"))
        root = ElementTree.fromstring(book.read(sheet_name))
        grid: list[list[str]] = []
        for row in root.iter():
            if _local(row.tag) != "row":
                continue
            values: list[str] = []
            for cell in row:
                if _local(cell.tag) != "c":
                    continue
                kind = cell.attrib.get("t")
                value = ""
                for child in cell:
                    if _local(child.tag) == "v" and child.text:
                        value = shared[int(child.text)] if kind == "s" else child.text
                    elif _local(child.tag) == "is":
                        value = "".join(node.text or "" for node in child.iter() if _local(node.tag) == "t")
                values.append(value.strip())
            if any(values):
                grid.append(values)
    if not grid:
        raise ValueError(f"No rows in {path}")
    header = [_column_key(name) for name in grid[0]]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in grid[1:]]


def _column_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _pick(row: dict[str, str], *names: str) -> str:
    for name in names:
        if row.get(name, "").strip():
            return row[name].strip()
    return ""


def _case_id(value: str) -> str:
    """Match chemo case 004 and immune case 004 as different patients."""
    text = str(value).lower()
    numbers = re.findall(r"\d+", text)
    if not numbers:
        return ""
    number = f"{int(numbers[-1]):03d}"
    if "immune" in text:
        return f"immunect_{number}"
    if "chemo" in text or "chomec" in text:
        return f"chomect1_{number}"
    return ""


def _subtype(value: str) -> str:
    text = value.strip().lower()
    if text in {"0", "luad", "adenocarcinoma"}:
        return "LUAD"
    if text in {"1", "lusc", "squamous", "squamouscellcarcinoma"}:
        return "LUSC"
    return value.strip()


def _number(value: str) -> int | float | str:
    text = value.strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def _label(row: dict[str, str]) -> dict:
    return {
        "subtype": _subtype(_pick(row, "ysub", "histologicalsubtype", "subtype", "histology")),
        "stage": _pick(row, "ytnm", "tnm", "stage"),
        "os_time": _number(_pick(row, "ostime", "osmonths", "overallsurvival")),
        "os_event": _number(_pick(row, "osevent", "ose")),
        "dfs_time": _number(_pick(row, "dfstime", "dfsmonths", "diseasefreesurvival")),
        "dfs_event": _number(_pick(row, "dfsevent", "dfse")),
    }


def _clinical_text(row: dict[str, str], treatment: str) -> str:
    fields = {
        "age": _pick(row, "age"),
        "sex": _pick(row, "sex", "gender"),
        "smoking": _pick(row, "smokingstatus", "smoking"),
        "tumor_diameter": _pick(row, "tumordiameter", "diameter"),
        "treatment": _pick(row, "treatmentgroup", "treatment", "treatmentinformation") or treatment,
    }
    lines = [f"{key}: {value}" for key, value in fields.items() if value]
    return "\n".join(lines)


def _chat_row(image_paths: list[Path], clinical: str, label: dict) -> dict:
    content: list[dict] = [
        {"type": "image_url", "image_url": {"url": _jpeg_data_uri(path)}} for path in image_paths
    ]
    content.append({"type": "text", "text": _INSTRUCTION + "\n\nClinical notes:\n" + clinical})
    return {
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": json.dumps(label, ensure_ascii=False, separators=(",", ":"))},
        ]
    }


def _slice_paths(patient_dir: Path) -> list[Path]:
    images = [
        path
        for path in patient_dir.rglob("*")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and "mask" not in path.as_posix().lower()
    ]
    images.sort()
    if len(images) <= _MAX_SLICES:
        return images
    step = (len(images) - 1) / (_MAX_SLICES - 1)
    return [images[round(i * step)] for i in range(_MAX_SLICES)]


def _treatment(path: Path) -> str:
    text = path.as_posix().lower()
    if "immune" in text:
        return "immunotherapy"
    if "chemo" in text:
        return "chemotherapy"
    return ""


def _patient_id_from_path(path: Path, root: Path) -> str:
    current = path
    while True:
        case_id = _case_id(current.name)
        if case_id:
            return case_id
        if current == root:
            return ""
        current = current.parent


def _patients(root: Path) -> dict[str, tuple[Path, str]]:
    found: dict[str, tuple[Path, str]] = {}
    for path in root.rglob("*"):
        if not path.is_dir() or not _slice_paths(path):
            continue
        # Keep the folder that holds the slices, not a parent that only contains it.
        if any(child.is_dir() and _slice_paths(child) for child in path.iterdir()):
            continue
        patient_id = _patient_id_from_path(path, root)
        if patient_id:
            found[patient_id] = (path, _treatment(path))
    return found


def _download_and_extract(data_dir: Path) -> Path:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit(
            "This dataset is gated. Open "
            "https://huggingface.co/datasets/FangDai/Multimodal_Lung_Cancer_Dataset-CT-Mask-Clinical "
            "accept the terms, then export HF_TOKEN and rerun this script."
        )
    archive = hf_hub_download(_REPO, _ARCHIVE, repo_type="dataset", token=token)
    extracted = data_dir / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    if not any(extracted.iterdir()):
        subprocess.run(["bsdtar", "-xf", archive, "-C", str(extracted)], check=True)
    return extracted


def _write(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    load_dotenv(data_dir.parent.parent / ".env", override=True)
    root = _download_and_extract(data_dir)
    tables = list(root.rglob("*.xlsx"))
    if not tables:
        raise SystemExit(f"No clinical.xlsx found under {root}")
    clinical = {
        _case_id(_pick(row, "patientid", "pid", "id")): row
        for row in _xlsx_rows(tables[0])
        if _case_id(_pick(row, "patientid", "pid", "id"))
    }
    patients = _patients(root)
    shared = sorted(set(clinical) & set(patients))
    missing = sorted(set(clinical) - set(patients))
    if missing:
        print(f"No CT slices for patients: {', '.join(missing)}")
    if len(shared) < 2:
        raise SystemExit(f"Need at least 2 matched patients, found {len(shared)}.")
    ordered = shared[:]
    random.Random(0).shuffle(ordered)
    n_test = min(max(1, round(len(ordered) * 0.2)), len(ordered) - 1)
    test_ids, train_ids = ordered[:n_test], ordered[n_test:]
    splits = {"lung_cancer_train.jsonl": train_ids, "lung_cancer_test.jsonl": test_ids}
    for name, ids in splits.items():
        rows = []
        for patient_id in ids:
            folder, treatment = patients[patient_id]
            rows.append(_chat_row(_slice_paths(folder), _clinical_text(clinical[patient_id], treatment), _label(clinical[patient_id])))
        _write(data_dir / name, rows)
        print(f"Wrote {len(rows)} patients to {data_dir / name}")


if __name__ == "__main__":
    main()
