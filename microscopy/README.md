# SZL DINOv3 microscopy qualification

This package qualifies a frozen Meta DINOv3 encoder for a microscopy tile workload. It treats model access, embedding extraction, leakage control, task metrics, determinism, and deployment readiness as separate gates. A green result requires a pinned 40-character Hub revision and a manifest with group-disjoint train and test splits.

## Qualification contract

- Use patient/specimen/slide IDs as `group`. A group may appear in one split only.
- Keep test labels and images out of training. The harness fits no model on test data.
- Record modality, stain, and magnification where available.
- Run on a representative, licensed dataset. The included manifest is a schema example, not evidence.
- A `PASS` is a research qualification for the supplied task and dataset. It is not a diagnostic or clinical claim.

## Run the deterministic CI self-test

Use Python 3.11 or newer in a dedicated microscopy environment. The main
inference application's root requirements retain a separate Hub dependency
line and must not be combined with this environment. Microscopy pins
Transformers 5.25.0 so dependency updates start from a known version; its
Hub 2.x, Torch 2.6+, vision and Safetensors requirements are declared together.

```bash
python -m microscopy.qualification --self-test
```

The metric self-test uses NumPy and does not check the model library APIs.
The separate dependency API job installs the actual microscopy requirements
and runs `python -B scripts/microscopy_runtime_smoke.py` on Python 3.11 and
3.12 with a CPU Torch 2.6 / Torchvision 0.21 compatibility fixture. It creates
a tiny untrained local DINOv3 model and synthetic images, forbids network
connections during the tests, and exercises processor loading, the service's
embedding path, register-token exclusion and qualification extraction.
It downloads no pretrained weights and performs no training or GPU work.

Passing this smoke test qualifies the exercised library APIs only. It does
not qualify the CUDA container, a gated pretrained model, a real microscopy
dataset, model quality or production deployment. Those gates remain separate.

## Run on a real microscopy manifest

```bash
python -m microscopy.qualification \
  --manifest /data/manifest.jsonl \
  --model-id facebook/dinov3-vits16-pretrain-lvd1689m \
  --revision <40-character-approved-hub-commit> \
  --output artifacts/dinov3-microscopy-qualification.json
```

The gated Meta repository must be accessible to the runtime through `HF_TOKEN`. Do not commit tokens or private images. The output receipt includes metric gates and a SHA-256 receipt identifier, while raw images and embeddings stay outside the repository.

## Model selection

Start with `facebook/dinov3-vits16-pretrain-lvd1689m` for a low-cost baseline. Re-run the exact manifest with the B/16 or L/16 variants only after the S/16 baseline is reproducible. Compare against a domain-specific baseline and retain the same group split.
