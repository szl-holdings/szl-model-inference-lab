"""Promote one immutable GitHub revision to the Hugging Face Space, exactly.

Root cause this closes (Dec 14, 2026): the Space SZLHOLDINGS/szl-model-inference-lab
served 503 SOURCE_INTEGRITY_MISMATCH because its files were not the files that
its own release.json binds. A hand promotion uploaded the 37-entry release.json
from this repository but only 26 of the bound files (microscopy/*, the DINOv3
workflow and its test were never uploaded), with a szl/SOURCE.json taken from a
different source tree, and an out-of-band Hub edit later rewrote README.md.
app.load_release_manifest() then failed closed, as designed.

This tool never relaxes that check. It refuses to publish unless every file the
manifest binds is present in a clean checkout of the named revision with the
bound digest; it uploads release.json together with every bound file in one Hub
commit; and it re-downloads every bound file from that Hub commit and verifies
the digests again, failing closed on any difference. Extra Hub files are only
reported, never deleted. The Hub token is read from the HF_TOKEN environment
variable and is never printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

MANIFEST = "release.json"
REVISION_VARIABLE = "SZL_GITHUB_SOURCE_REVISION"


def sha256_source_bytes(data: bytes) -> str:
    """Same normalization as app.sha256_source_file (Git-canonical LF text)."""

    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def load_manifest(root: Path) -> dict:
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    files = manifest.get("source_files")
    if not isinstance(files, dict) or not files:
        raise SystemExit("PROMOTION_REFUSED: release.json binds no source files")
    for relative in files:
        if relative.startswith("/") or ".." in Path(relative).parts:
            raise SystemExit(f"PROMOTION_REFUSED: unsafe manifest path {relative!r}")
    return manifest


def promotion_set(manifest: dict) -> list[str]:
    """Exactly the bound files plus the manifest that binds them."""

    return sorted({*manifest["source_files"], MANIFEST})


def verify_tree(root: Path, manifest: dict) -> list[str]:
    """Return every binding failure; an empty list means the tree is exact."""

    failures = []
    for relative, expected in sorted(manifest["source_files"].items()):
        path = root / relative
        if not path.is_file() or path.is_symlink():
            failures.append(f"MISSING {relative}")
        elif sha256_source_bytes(path.read_bytes()) != expected:
            failures.append(f"MISMATCH {relative}")
    return failures


def require_clean_revision(root: Path, revision: str) -> None:
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise SystemExit("PROMOTION_REFUSED: --revision must be a full lowercase Git SHA")
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if head != revision:
        raise SystemExit(f"PROMOTION_REFUSED: checkout HEAD {head} is not {revision}")
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise SystemExit("PROMOTION_REFUSED: checkout has uncommitted changes")


def publish(root: Path, manifest: dict, repo_id: str, revision: str, bind_variable: bool) -> dict:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    if token is None:
        raise SystemExit("PROMOTION_REFUSED: HF_TOKEN is not set")
    api = HfApi(token=token)
    operations = [
        CommitOperationAdd(path_in_repo=relative, path_or_fileobj=str(root / relative))
        for relative in promotion_set(manifest)
    ]
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="space",
        operations=operations,
        commit_message=f"promote: exact szl-holdings/szl-model-inference-lab source {revision}",
    )
    space_sha = commit.oid
    failures = []
    for relative, expected in sorted(manifest["source_files"].items()):
        local = hf_hub_download(
            repo_id, relative, repo_type="space", revision=space_sha, token=token, force_download=True
        )
        if sha256_source_bytes(Path(local).read_bytes()) != expected:
            failures.append(f"HUB_MISMATCH {relative}")
    hub_files = set(api.list_repo_files(repo_id, repo_type="space", revision=space_sha))
    extra = sorted(hub_files - set(promotion_set(manifest)) - {".gitattributes"})
    if failures:
        raise SystemExit("PROMOTION_READBACK_FAILED: " + ", ".join(failures))
    if bind_variable:
        api.add_space_variable(repo_id, REVISION_VARIABLE, revision)
    return {"space_sha": space_sha, "uploaded": len(operations), "extra_hub_files": extra}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", default=".", type=Path)
    parser.add_argument("--repo-id", default="SZLHOLDINGS/szl-model-inference-lab")
    parser.add_argument("--revision", help="full Git SHA of the clean checkout being promoted")
    parser.add_argument("--publish", action="store_true", help="write to the Hub (default: verify only)")
    parser.add_argument("--bind-revision-variable", action="store_true",
                        help=f"after readback succeeds, set the non-secret {REVISION_VARIABLE} Space variable")
    args = parser.parse_args(argv)
    root = args.source_dir.resolve()
    manifest = load_manifest(root)
    failures = verify_tree(root, manifest)
    report = {"release_id": manifest.get("release_id"), "bound_files": len(manifest["source_files"]),
              "local_failures": failures}
    if failures:
        print(json.dumps(report, indent=2))
        return 1
    if args.publish:
        require_clean_revision(root, args.revision or "")
        report.update(publish(root, manifest, args.repo_id, args.revision, args.bind_revision_variable))
        report["revision"] = args.revision
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
