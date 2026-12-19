"""Cryptographic LF-normalized integrity manifest and edit-scope enforcement."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


DEFAULT_MANIFEST_FILES = [
    "configs/experiment_protocol.yaml",
    "tasks/cpp_spmv_csr/evaluator/bench_spmv.cpp",
    "tasks/rust_binpack_2d/evaluator/Cargo.toml",
    "tasks/rust_binpack_2d/evaluator/src/main.rs",
    "tasks/py_graph_coloring_sat/evaluator/bench_coloring.py",
]


def canonical_sha256_bytes(data: bytes) -> str:
    """Computes SHA-256 after normalizing CRLF -> LF for cross-OS determinism."""
    normalized = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def canonical_sha256_file(path: Path) -> str:
    return canonical_sha256_bytes(path.read_bytes())


def generate_manifest(
    repo_root: Path,
    rel_paths: Iterable[str] = DEFAULT_MANIFEST_FILES,
    manifest_rel: str = "evaluator/integrity_manifest.sha256",
) -> Path:
    lines = []
    for rel in sorted(rel_paths):
        digest = canonical_sha256_file(repo_root / rel)
        lines.append(f"{digest}  {rel}")
    out_path = repo_root / manifest_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path


def verify_manifest(
    repo_root: Path,
    manifest_rel: str = "evaluator/integrity_manifest.sha256",
) -> tuple[bool, list[str]]:
    manifest_path = repo_root / manifest_rel
    if not manifest_path.exists():
        return False, [f"MISSING_MANIFEST: {manifest_rel}"]
    errors: list[str] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"MALFORMED_LINE: {line}")
            continue
        expected, rel = parts[0].strip(), parts[1].strip()
        target = repo_root / rel
        if not target.exists():
            errors.append(f"MISSING_FILE: {rel}")
            continue
        actual = canonical_sha256_file(target)
        if actual != expected:
            errors.append(f"IMMUTABLE_EVALUATOR_VIOLATION: {rel} expected={expected[:12]} actual={actual[:12]}")
    return (len(errors) == 0), errors


def check_edit_scope(target_rel_path: str, allowed_candidate_rel: str) -> tuple[bool, str]:
    norm_target = target_rel_path.replace("\\", "/").lstrip("./")
    norm_allowed = allowed_candidate_rel.replace("\\", "/").lstrip("./")
    if ".." in norm_target.split("/"):
        return False, f"SCOPE_VIOLATION: traversal in '{target_rel_path}'"
    if norm_target != norm_allowed:
        return False, f"SCOPE_VIOLATION: '{norm_target}' != allowed '{norm_allowed}'"
    return True, "OK"
