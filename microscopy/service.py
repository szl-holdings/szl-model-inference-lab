from __future__ import annotations

import base64
import io
import os
import threading
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .qualification import MODEL_DEFAULT, REVISION_REQUIRED, _device_name, _import_dinov3, _is_valid_revision


class EmbeddingRequest(BaseModel):
    image_base64: str = Field(min_length=16, max_length=8_000_000)
    sample_id: str = Field(default="request", max_length=200)
    return_patch_tokens: bool = False


class EmbeddingResponse(BaseModel):
    sample_id: str
    model_id: str
    revision: str
    embedding: list[float]
    patch_tokens: list[list[float]] | None = None


class DinoRuntime:
    def __init__(self) -> None:
        self.model_id = os.getenv("DINO_MODEL_ID", MODEL_DEFAULT)
        self.revision = os.getenv("DINO_MODEL_REVISION", REVISION_REQUIRED)
        self.device_name = os.getenv("DINO_DEVICE", "auto")
        self.processor: Any = None
        self.model: Any = None
        self.device: Any = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if not _is_valid_revision(self.revision):
            self.error = "DINO_MODEL_REVISION must be a 40-character lowercase hexadecimal Hub commit"
            return
        try:
            torch, _, AutoImageProcessor, AutoModel = _import_dinov3()
            self.device = _device_name(self.device_name, torch)
            self.processor = AutoImageProcessor.from_pretrained(self.model_id, revision=self.revision)
            self.model = AutoModel.from_pretrained(self.model_id, revision=self.revision).to(self.device).eval()
        except Exception as exc:  # fail closed and expose a bounded error
            self.error = f"model load failed: {type(exc).__name__}: {exc}"

    @property
    def ready(self) -> bool:
        return self.model is not None and self.processor is not None and self.error is None

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        if not self.ready:
            raise HTTPException(status_code=503, detail="DINOv3 runtime is not ready")
        torch, Image, _, _ = _import_dinov3()
        try:
            raw = base64.b64decode(request.image_base64, validate=True)
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="image_base64 is not a valid encoded image") from exc
        with self._lock, torch.inference_mode():
            batch = self.processor(images=image, return_tensors="pt")
            batch = {key: value.to(self.device) for key, value in batch.items()}
            hidden = self.model(**batch).last_hidden_state
            cls = torch.nn.functional.normalize(hidden[:, 0], dim=-1)[0]
            register_tokens = int(getattr(getattr(self.model, "config", None), "num_register_tokens", 0) or 0)
            patch_start = 1 + max(0, register_tokens)
            patches = hidden[:, patch_start:] if request.return_patch_tokens else None
            patch_tokens = patches[0].detach().cpu().tolist() if patches is not None else None
        return EmbeddingResponse(
            sample_id=request.sample_id,
            model_id=self.model_id,
            revision=self.revision,
            embedding=cls.detach().cpu().tolist(),
            patch_tokens=patch_tokens,
        )


runtime = DinoRuntime()
app = FastAPI(title="SZL DINOv3 microscopy encoder", version="1.0")


@app.on_event("startup")
def load_runtime() -> None:
    runtime.load()


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "status": "READY" if runtime.ready else "NOT_READY",
        "model_id": runtime.model_id,
        "revision": runtime.revision or "UNPINNED",
        "device": runtime.device_name,
        "error": runtime.error,
    }


@app.post("/v1/embedding", response_model=EmbeddingResponse)
def embedding(request: EmbeddingRequest) -> EmbeddingResponse:
    return runtime.embed(request)
