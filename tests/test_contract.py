from app import MAX_INPUT_CHARS, MODEL_ID, health_payload, infer


def test_health_contract():
    payload = health_payload()
    assert "szl-model-inference-lab" in payload
    assert MODEL_ID


def test_empty_prompt_is_safe():
    assert infer("") == "Enter a prompt."


def test_prompt_limit_is_enforced_without_loading_weights():
    result = infer("x" * (MAX_INPUT_CHARS + 1))
    assert "exceeds" in result
