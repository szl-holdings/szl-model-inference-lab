from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("promote_space", ROOT / "scripts" / "promote_space.py")
promote_space = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(promote_space)


class ReleasePromotionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = promote_space.load_manifest(ROOT)

    def test_every_bound_file_is_in_tree_with_its_digest(self) -> None:
        self.assertEqual(promote_space.verify_tree(ROOT, self.manifest), [])

    def test_promotion_uploads_the_manifest_and_every_bound_file(self) -> None:
        promoted = promote_space.promotion_set(self.manifest)
        self.assertIn("release.json", promoted)
        self.assertEqual(set(promoted), set(self.manifest["source_files"]) | {"release.json"})

    def test_digest_matches_the_runtime_integrity_check(self) -> None:
        import app

        for relative in ("README.md", "szl/SOURCE.json", "app.py"):
            self.assertEqual(
                promote_space.sha256_source_bytes((ROOT / relative).read_bytes()),
                app.sha256_source_file(ROOT / relative),
            )

    def test_partial_or_edited_tree_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            copy = Path(scratch) / "tree"
            shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git"))
            (copy / "microscopy" / "service.py").unlink()
            with (copy / "README.md").open("a", encoding="utf-8") as handle:
                handle.write("\nout-of-band edit\n")
            failures = promote_space.verify_tree(copy, self.manifest)
            self.assertIn("MISSING microscopy/service.py", failures)
            self.assertIn("MISMATCH README.md", failures)
            self.assertEqual(promote_space.main(["--source-dir", str(copy)]), 1)


if __name__ == "__main__":
    unittest.main()
