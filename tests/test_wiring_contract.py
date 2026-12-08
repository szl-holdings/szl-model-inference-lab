from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class WiringContractTests(unittest.TestCase):
    def test_github_source_is_explicit_and_receipt_gated(self) -> None:
        value = json.loads((ROOT / "SZL_GITHUB_SOURCE.json").read_text())
        self.assertEqual(value["repository"], "szl-holdings/szl-model-inference-lab")
        self.assertEqual(value["canonical_source"], "github_protected_main")
        self.assertEqual(value["hf_space"], "SZLHOLDINGS/szl-model-inference-lab")
        self.assertIn("source_sha_match", value["verification"]["required"])
        self.assertEqual(value["verification"]["promotion"], "receipt-gated")

    def test_runtime_entrypoint_and_pins_are_present(self) -> None:
        dockerfile = (ROOT / "Dockerfile").read_text()
        requirements = (ROOT / "requirements.txt").read_text()
        self.assertIn('CMD ["python", "-m", "uvicorn", "app_governed:app"', dockerfile)
        self.assertIn("HF_HUB_OFFLINE=1", dockerfile)
        self.assertIn("szl-forge-inference @ https://github.com/", requirements)
        self.assertIn("szl-second-brain @ https://github.com/", requirements)
        self.assertIn("szl-nemo @ https://github.com/", requirements)

    def test_control_plane_and_artifact_contracts_are_in_tree(self) -> None:
        required = (
            "app_governed.py",
            "inference/production.py",
            "inference/validate_control_plane.py",
            "formula_atlas_contract.py",
            "formula_atlas/formula-atlas.v1.json",
            "release.json",
            "verify_governed_live.py",
        )
        for relative in required:
            self.assertTrue((ROOT / relative).is_file(), relative)

    def test_ci_runs_the_contract_and_full_suite(self) -> None:
        workflow = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn("python -I -B -m unittest discover -s tests -p 'test_wiring_contract.py' -v", workflow)
        self.assertIn("python -I -B -m unittest discover -s tests -p 'test_*.py' -v", workflow)


if __name__ == "__main__":
    unittest.main()
