from microscopy.qualification import QualificationConfig, Sample, evaluate_embeddings, run_self_test, validate_manifest
import numpy as np


def test_self_test_passes():
    result = run_self_test()
    assert result.status == "PASS"
    assert result.gates["group_disjoint"]
    assert result.metrics["knn_accuracy"] == 1.0


def test_group_leakage_is_rejected():
    samples = [
        Sample("a.png", "a", "train", "patient-1"),
        Sample("b.png", "a", "test", "patient-1"),
    ]
    errors = validate_manifest(samples)
    assert any("group leakage" in error for error in errors)


def test_score_requires_pinned_revision_for_green():
    samples = [
        Sample("a.png", "a", "train", "patient-1", sample_id="train-a"),
        Sample("b.png", "a", "test", "patient-2", sample_id="test-b"),
    ]
    embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    result = evaluate_embeddings(samples, embeddings, determinism_cosine=1.0)
    assert result.status == "HOLD"
    assert any("revision" in warning for warning in result.warnings)


def test_revision_must_be_an_immutable_lower_hex_commit():
    samples = [
        Sample("a.png", "a", "train", "patient-1", sample_id="train-a"),
        Sample("b.png", "a", "test", "patient-2", sample_id="test-b"),
    ]
    embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    result = evaluate_embeddings(
        samples,
        embeddings,
        revision="f" * 39 + "G",
        determinism_cosine=1.0,
    )
    assert result.status == "HOLD"
    assert result.gates["revision"] is False


def test_batch_size_must_be_positive():
    try:
        QualificationConfig(batch_size=0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("expected non-positive batch size to fail")
