from microscopy.qualification import Sample, evaluate_embeddings, run_self_test, validate_manifest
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
