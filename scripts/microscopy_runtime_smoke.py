"""Exercise the real microscopy dependency APIs with tiny, locally created weights.

This CPU-only test downloads no pretrained model and proves no dataset quality.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel, DINOv3ViTConfig, DINOv3ViTImageProcessor

from microscopy.qualification import QualificationConfig, Sample, extract_dinov3_embeddings
from microscopy.service import DinoRuntime, EmbeddingRequest


class MicroscopyRuntimeSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(17)
        for target in ("socket.socket.connect", "socket.socket.connect_ex", "socket.create_connection", "socket.getaddrinfo"):
            guard = patch(target, side_effect=AssertionError("network forbidden in smoke test"))
            guard.start()
            cls.addClassCleanup(guard.stop)
        cls.temp = tempfile.TemporaryDirectory(prefix="microscopy-smoke-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.model_dir = cls.root / "tiny-local-dinov3"
        config = DINOv3ViTConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, image_size=32, patch_size=16,
            num_register_tokens=2,
        )
        model = AutoModel.from_config(config, attn_implementation="eager")
        model.save_pretrained(cls.model_dir, safe_serialization=True)
        processor = DINOv3ViTImageProcessor(
            size={"height": 32, "width": 32}, do_resize=True, do_center_crop=False,
        )
        processor.save_pretrained(cls.model_dir)
        cls.image = Image.new("RGB", (32, 32), color=(64, 128, 192))
        cls.image_path = cls.root / "synthetic.png"
        cls.image.save(cls.image_path)
        buffer = io.BytesIO()
        cls.image.save(buffer, format="PNG")
        cls.encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    def make_runtime(self) -> DinoRuntime:
        runtime = DinoRuntime()
        runtime.model_id = str(self.model_dir)
        runtime.revision = "0" * 40
        runtime.device_name = "cpu"
        runtime.load()
        self.assertTrue(runtime.ready, runtime.error)
        self.assertEqual(str(runtime.device), "cpu")
        return runtime

    def test_auto_processor_local_round_trip(self) -> None:
        processor = AutoImageProcessor.from_pretrained(self.model_dir, local_files_only=True)
        batch = processor(images=self.image, return_tensors="pt")
        self.assertEqual(tuple(batch["pixel_values"].shape), (1, 3, 32, 32))
        self.assertTrue(torch.isfinite(batch["pixel_values"]).all().item())

    def test_service_embedding_and_register_token_exclusion(self) -> None:
        runtime = self.make_runtime()
        result = runtime.embed(EmbeddingRequest(image_base64=self.encoded, return_patch_tokens=True))
        self.assertEqual(len(result.embedding), 32)
        self.assertTrue(np.isfinite(result.embedding).all())
        self.assertAlmostEqual(float(np.linalg.norm(result.embedding)), 1.0, places=5)
        self.assertEqual(np.asarray(result.patch_tokens).shape, (4, 32))
        no_patches = runtime.embed(EmbeddingRequest(image_base64=self.encoded))
        self.assertIsNone(no_patches.patch_tokens)

    def test_qualification_extraction_uses_real_local_model(self) -> None:
        samples = [
            Sample(str(self.image_path), "synthetic", "train", "group-a"),
            Sample(str(self.image_path), "synthetic", "test", "group-b"),
        ]
        config = QualificationConfig(model_id=str(self.model_dir), revision="0" * 40, device="cpu", batch_size=1)
        embeddings, determinism = extract_dinov3_embeddings(samples, config)
        self.assertEqual(embeddings.shape, (2, 32))
        self.assertTrue(np.isfinite(embeddings).all())
        np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
        self.assertGreater(determinism, 0.99999)

    def test_unpinned_runtime_stays_unready(self) -> None:
        runtime = DinoRuntime()
        runtime.revision = "main"
        runtime.load()
        self.assertFalse(runtime.ready)
        self.assertIn("40-character", runtime.error)


if __name__ == "__main__":
    unittest.main(verbosity=2)
