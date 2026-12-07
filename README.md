---
title: SZL Model Inference Lab
emoji: 🧪
colorFrom: cyan
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# SZL Model Inference Lab

Python-first Hugging Face Space for bounded, receipt-aligned model inference.

## Runtime contract

- Source of truth: [szl-holdings/szl-model-inference-lab](https://github.com/szl-holdings/szl-model-inference-lab)
- Space: [SZLHOLDINGS/szl-model-inference-lab](https://huggingface.co/spaces/SZLHOLDINGS/szl-model-inference-lab)
- Model selection: `SZL_MODEL_ID` environment variable; weights are loaded lazily.
- Input limit: 4,000 characters.
- Generation limit: 512 new tokens.
- Evidence marker: [SZL_ESTATE_MANAGED.json](SZL_ESTATE_MANAGED.json)
- CI: Python compile, Ruff, and contract tests on every push and pull request.

The service returns an explicit `MODEL_UNAVAILABLE` result when the configured model cannot be loaded. A healthy container or running Space does not by itself prove that weights loaded or that production inference is ready.

## Local verification

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m py_compile app.py
```

See [docs/QUARTET.md](docs/QUARTET.md) for the Python, Material-style UI, Rust, and Lean boundary.
