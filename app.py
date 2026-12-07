"""SZL model inference lab.

The Space is deliberately lazy: importing this module never downloads weights.
Set SZL_MODEL_ID to a permitted model revision in the Space environment.
"""
from __future__ import annotations

import json
import os
from typing import Any

MODEL_ID = os.getenv("SZL_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_INPUT_CHARS = 4000
DEFAULT_MAX_NEW_TOKENS = 128
_PIPELINE: Any | None = None
_LOAD_ERROR: str | None = None


def _load_pipeline() -> Any:
    global _PIPELINE, _LOAD_ERROR
    if _PIPELINE is not None:
        return _PIPELINE
    if _LOAD_ERROR is not None:
        raise RuntimeError(_LOAD_ERROR)
    try:
        from transformers import pipeline
        _PIPELINE = pipeline("text-generation", model=MODEL_ID)
        return _PIPELINE
    except Exception as exc:  # model availability is an operational runtime concern
        _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(_LOAD_ERROR) from exc


def infer(prompt: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> str:
    """Run one bounded generation request and return a user-safe result."""
    prompt = (prompt or "").strip()
    if not prompt:
        return "Enter a prompt."
    if len(prompt) > MAX_INPUT_CHARS:
        return f"Prompt exceeds the {MAX_INPUT_CHARS}-character limit."
    max_new_tokens = max(1, min(int(max_new_tokens), 512))
    try:
        generator = _load_pipeline()
        output = generator(prompt, max_new_tokens=max_new_tokens, do_sample=False)
        if isinstance(output, list) and output:
            text = output[0].get("generated_text", "")
            return str(text)[len(prompt):].strip() or str(text).strip()
        return "The model returned no text."
    except RuntimeError as exc:
        return f"MODEL_UNAVAILABLE: {exc}"


def health_payload() -> str:
    return json.dumps(
        {
            "service": "szl-model-inference-lab",
            "status": "ready",
            "model_id": MODEL_ID,
            "source_repo": "szl-holdings/szl-model-inference-lab",
            "source_policy": "GitHub protected main -> immutable Space revision",
            "weights_loaded": _PIPELINE is not None,
        },
        sort_keys=True,
    )


def build_demo() -> Any:
    import gradio as gr

    css = """
    .szl-shell { max-width: 960px; margin: auto; }
    .szl-title { color: #155e75; }
    """
    with gr.Blocks(title="SZL Model Inference Lab", css=css) as demo:
        gr.Markdown("# SZL Model Inference Lab", elem_classes=["szl-title"])
        gr.Markdown("A fail-closed, receipt-aligned inference surface. Model loading is lazy.")
        prompt = gr.Textbox(label="Prompt", lines=5, max_lines=10)
        max_tokens = gr.Slider(1, 512, value=DEFAULT_MAX_NEW_TOKENS, step=1, label="Max new tokens")
        output = gr.Textbox(label="Output", lines=8)
        run = gr.Button("Run inference", variant="primary")
        run.click(infer, inputs=[prompt, max_tokens], outputs=output)
        gr.JSON(value=json.loads(health_payload()), label="Runtime contract")
    return demo


if __name__ == "__main__":
    build_demo().launch()
