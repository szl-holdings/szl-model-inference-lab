from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

MODEL_DEFAULT = "facebook/dinov3-vits16-pretrain-lvd1689m"
REVISION_REQUIRED = ""
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def _is_valid_revision(revision: str) -> bool:
    return bool(REVISION_PATTERN.fullmatch(revision.strip()))


@dataclass(frozen=True)
class Sample:
    """One microscopy tile and its leakage-control metadata."""

    image: str
    label: str
    split: str
    group: str
    sample_id: str = ""
    modality: str = "unknown"
    stain: str = "unknown"
    magnification: str = "unknown"

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Sample":
        required = ("image", "label", "split", "group")
        missing = [key for key in required if not str(row.get(key, "")).strip()]
        if missing:
            raise ValueError(f"manifest row missing required fields: {', '.join(missing)}")
        return cls(
            image=str(row["image"]),
            label=str(row["label"]),
            split=str(row["split"]).lower(),
            group=str(row["group"]),
            sample_id=str(row.get("sample_id") or row["image"]),
            modality=str(row.get("modality") or "unknown"),
            stain=str(row.get("stain") or "unknown"),
            magnification=str(row.get("magnification") or "unknown"),
        )


@dataclass(frozen=True)
class QualificationConfig:
    model_id: str = MODEL_DEFAULT
    revision: str = REVISION_REQUIRED
    batch_size: int = 16
    device: str = "auto"
    min_knn_accuracy: float = 0.70
    min_macro_f1: float = 0.65
    min_recall_at_5: float = 0.80
    min_determinism_cosine: float = 0.999
    max_samples: int = 10_000

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")


@dataclass
class QualificationResult:
    status: str
    model_id: str
    revision: str
    sample_count: int
    class_count: int
    splits: dict[str, int]
    group_overlap: list[str]
    metrics: dict[str, float]
    gates: dict[str, bool]
    warnings: list[str] = field(default_factory=list)
    receipt_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() in {".json", ".jsonl"}:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        value = json.loads(text)
        if isinstance(value, dict):
            value = value.get("samples", value.get("data", []))
        if not isinstance(value, list):
            raise ValueError("JSON manifest must be a list or an object with a samples list")
        return value
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    raise ValueError("manifest must be .json, .jsonl, or .csv")


def validate_manifest(samples: Sequence[Sample], *, max_samples: int = 10_000) -> list[str]:
    """Validate split and group boundaries before any model is run."""
    errors: list[str] = []
    if not samples:
        errors.append("manifest is empty")
        return errors
    if len(samples) > max_samples:
        errors.append(f"manifest has {len(samples)} rows, above max_samples={max_samples}")
    allowed = {"train", "validation", "val", "test"}
    for idx, sample in enumerate(samples):
        if sample.split not in allowed:
            errors.append(f"row {idx} has unsupported split {sample.split!r}")
        if not sample.label.strip():
            errors.append(f"row {idx} has an empty label")
        if not sample.group.strip():
            errors.append(f"row {idx} has an empty group")
        if not sample.image.strip():
            errors.append(f"row {idx} has an empty image path")
    sample_counts: dict[str, int] = {}
    for sample in samples:
        sample_counts[sample.sample_id] = sample_counts.get(sample.sample_id, 0) + 1
    duplicates = sorted(item for item, count in sample_counts.items() if count > 1)
    if duplicates:
        errors.append("duplicate sample_id values: " + ", ".join(duplicates[:10]))
    groups_by_split: dict[str, set[str]] = {}
    for sample in samples:
        groups_by_split.setdefault(sample.split, set()).add(sample.group)
    split_names = sorted(groups_by_split)
    overlaps: list[str] = []
    for left_idx, left in enumerate(split_names):
        for right in split_names[left_idx + 1 :]:
            overlaps.extend(sorted(groups_by_split[left] & groups_by_split[right]))
    if overlaps:
        errors.append("group leakage across splits: " + ", ".join(sorted(set(overlaps))[:20]))
    if "train" not in groups_by_split or "test" not in groups_by_split:
        errors.append("manifest requires both train and test splits")
    return errors


def load_manifest(path: str | Path, *, max_samples: int = 10_000) -> list[Sample]:
    path = Path(path)
    samples = [Sample.from_dict(row) for row in _read_rows(path)]
    errors = validate_manifest(samples, max_samples=max_samples)
    if errors:
        raise ValueError("invalid microscopy manifest:\n- " + "\n- ".join(errors))
    return samples


def _group_overlap(samples: Sequence[Sample]) -> list[str]:
    by_split: dict[str, set[str]] = {}
    for sample in samples:
        by_split.setdefault(sample.split, set()).add(sample.group)
    names = sorted(by_split)
    overlap: set[str] = set()
    for idx, left in enumerate(names):
        for right in names[idx + 1 :]:
            overlap.update(by_split[left] & by_split[right])
    return sorted(overlap)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> float:
    scores: list[float] = []
    for label in labels:
        tp = float(np.sum((y_true == label) & (y_pred == label)))
        fp = float(np.sum((y_true != label) & (y_pred == label)))
        fn = float(np.sum((y_true == label) & (y_pred != label)))
        denom = 2 * tp + fp + fn
        scores.append((2 * tp / denom) if denom else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _cosine_matrix(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    query = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
    reference = reference / np.maximum(np.linalg.norm(reference, axis=1, keepdims=True), 1e-12)
    return query @ reference.T


def _knn_predict(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    similarities = _cosine_matrix(test_embeddings, train_embeddings)
    predictions: list[str] = []
    topk_labels: list[list[str]] = []
    k = max(1, min(k, len(train_labels)))
    for row in similarities:
        indices = np.argsort(-row)[:k]
        labels, counts = np.unique(train_labels[indices], return_counts=True)
        predictions.append(str(labels[np.argmax(counts)]))
        topk_labels.append([str(label) for label in train_labels[indices]])
    return np.asarray(predictions), np.asarray(topk_labels, dtype=object)


def evaluate_embeddings(
    samples: Sequence[Sample],
    embeddings: np.ndarray,
    *,
    model_id: str = MODEL_DEFAULT,
    revision: str = REVISION_REQUIRED,
    determinism_cosine: float | None = None,
    config: QualificationConfig | None = None,
) -> QualificationResult:
    """Score a frozen encoder without fitting on test data."""
    config = config or QualificationConfig(model_id=model_id, revision=revision)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(samples):
        raise ValueError("embeddings must be a 2-D array with one row per sample")
    errors = validate_manifest(samples, max_samples=config.max_samples)
    if errors:
        raise ValueError("cannot score invalid manifest:\n- " + "\n- ".join(errors))
    train_idx = np.asarray([i for i, sample in enumerate(samples) if sample.split == "train"])
    test_idx = np.asarray([i for i, sample in enumerate(samples) if sample.split == "test"])
    train_labels = np.asarray([samples[i].label for i in train_idx])
    test_labels = np.asarray([samples[i].label for i in test_idx])
    predicted, topk = _knn_predict(embeddings[train_idx], train_labels, embeddings[test_idx], k=5)
    labels = sorted({sample.label for sample in samples})
    accuracy = float(np.mean(predicted == test_labels)) if len(test_labels) else 0.0
    macro_f1 = _macro_f1(test_labels, predicted, labels)
    recall5 = float(np.mean([truth in row for truth, row in zip(test_labels, topk)])) if len(test_labels) else 0.0
    metrics = {
        "knn_accuracy": accuracy,
        "macro_f1": macro_f1,
        "recall_at_5": recall5,
        "determinism_cosine": float(determinism_cosine if determinism_cosine is not None else 0.0),
    }
    overlap = _group_overlap(samples)
    gates = {
        "group_disjoint": not overlap,
        "knn_accuracy": accuracy >= config.min_knn_accuracy,
        "macro_f1": macro_f1 >= config.min_macro_f1,
        "recall_at_5": recall5 >= config.min_recall_at_5,
        "determinism": metrics["determinism_cosine"] >= config.min_determinism_cosine,
        "revision": revision_valid,
    }
    warnings: list[str] = []
    revision_valid = _is_valid_revision(config.revision)
    if not revision_valid:
        warnings.append("model revision is not pinned to a 40-character lowercase hexadecimal Hub commit")
    if any(sample.modality == "unknown" for sample in samples):
        warnings.append("some rows omit modality metadata")
    status = "PASS" if all(gates.values()) else "HOLD"
    receipt = {
        "schema": "szl.microscopy.dinov3.qualification/v1",
        "model_id": model_id,
        "revision": revision,
        "sample_ids": [sample.sample_id for sample in samples],
        "metrics": metrics,
        "gates": gates,
    }
    receipt_sha = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    splits: dict[str, int] = {}
    for sample in samples:
        splits[sample.split] = splits.get(sample.split, 0) + 1
    return QualificationResult(
        status=status,
        model_id=model_id,
        revision=revision,
        sample_count=len(samples),
        class_count=len(labels),
        splits=splits,
        group_overlap=overlap,
        metrics=metrics,
        gates=gates,
        warnings=warnings,
        receipt_sha256=receipt_sha,
    )


def _synthetic_samples() -> tuple[list[Sample], np.ndarray, float]:
    """Deterministic self-test data for CI. It exercises gates without model weights."""
    rng = np.random.default_rng(17)
    samples: list[Sample] = []
    vectors: list[np.ndarray] = []
    for split, groups in (("train", range(4)), ("test", range(4, 6))):
        for group_id in groups:
            for class_id in range(3):
                vector = np.zeros(8, dtype=np.float32)
                vector[class_id] = 1.0
                vector += rng.normal(0, 0.01, size=8).astype(np.float32)
                samples.append(Sample(
                    image=f"synthetic/{split}/{group_id}-{class_id}.png",
                    label=f"class-{class_id}", split=split, group=f"patient-{group_id}",
                    sample_id=f"{split}-{group_id}-{class_id}", modality="synthetic",
                ))
                vectors.append(vector)
    return samples, np.stack(vectors), 1.0


def run_self_test() -> QualificationResult:
    samples, embeddings, determinism = _synthetic_samples()
    config = QualificationConfig(revision="0" * 40)
    return evaluate_embeddings(samples, embeddings, model_id="synthetic/self-test", revision=config.revision, determinism_cosine=determinism, config=config)


def _import_dinov3():
    try:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        raise RuntimeError(
            "real DINOv3 qualification needs torch, transformers, and pillow. "
            "Install microscopy/requirements.txt."
        ) from exc
    return torch, Image, AutoImageProcessor, AutoModel


def _device_name(requested: str, torch: Any) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_image(path: Path, Image: Any) -> Any:
    image = Image.open(path)
    if image.mode in {"L", "I", "I;16", "F"}:
        image = image.convert("RGB")
    elif image.mode != "RGB":
        image = image.convert("RGB")
    return image


def extract_dinov3_embeddings(
    samples: Sequence[Sample],
    config: QualificationConfig,
) -> tuple[np.ndarray, float]:
    """Extract normalized CLS embeddings and repeat-pass determinism."""
    if not _is_valid_revision(config.revision):
        raise ValueError("real qualification requires --revision with a 40-character lowercase hexadecimal Hub commit")
    torch, Image, AutoImageProcessor, AutoModel = _import_dinov3()
    device = _device_name(config.device, torch)
    processor = AutoImageProcessor.from_pretrained(config.model_id, revision=config.revision)
    model = AutoModel.from_pretrained(config.model_id, revision=config.revision).to(device).eval()
    paths = [Path(sample.image) for sample in samples]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    outputs: list[np.ndarray] = []
    for start in range(0, len(paths), config.batch_size):
        images = [_load_image(path, Image) for path in paths[start : start + config.batch_size]]
        batch = processor(images=images, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state[:, 0]
            hidden = torch.nn.functional.normalize(hidden, dim=-1)
        outputs.append(hidden.detach().cpu().numpy().astype(np.float32))
    embeddings = np.concatenate(outputs, axis=0)
    # Repeat one fixed batch to detect nondeterministic inference before scoring.
    repeat_images = [_load_image(path, Image) for path in paths[: min(config.batch_size, len(paths))]]
    repeat = processor(images=repeat_images, return_tensors="pt")
    repeat = {key: value.to(device) for key, value in repeat.items()}
    with torch.inference_mode():
        repeated = torch.nn.functional.normalize(model(**repeat).last_hidden_state[:, 0], dim=-1)
    first = torch.from_numpy(embeddings[: len(repeated)]).to(device)
    determinism = float(torch.nn.functional.cosine_similarity(first, repeated, dim=-1).mean().item())
    return embeddings, determinism


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-id", default=MODEL_DEFAULT)
    parser.add_argument("--revision", required=False, default="")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv or sys.argv[1:])
    if args.self_test:
        result = run_self_test()
    else:
        if not args.manifest:
            raise SystemExit("--manifest is required unless --self-test is used")
        if args.batch_size <= 0:
            raise SystemExit("--batch-size must be a positive integer")
        samples = load_manifest(args.manifest)
        config = QualificationConfig(
            model_id=args.model_id,
            revision=args.revision,
            batch_size=args.batch_size,
            device=args.device,
        )
        embeddings, determinism = extract_dinov3_embeddings(samples, config)
        result = evaluate_embeddings(samples, embeddings, model_id=config.model_id, revision=config.revision, determinism_cosine=determinism, config=config)
    payload = json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if result.status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
