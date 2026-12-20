"""Cryptographic LF-normalized integrity manifest and edit-scope enforcement."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


def discover_manifest_files(repo_root: Path) -> list[str]:
    """Deterministically discovers protocol YAML and all immutable task evaluator files."""
    files: set[str] = set()
    proto = repo_root / "configs" / "experiment_protocol.yaml"
    if proto.exists():
        files.add("configs/experiment_protocol.yaml")
    tasks_dir = repo_root / "tasks"
    if tasks_dir.exists():
        for eval_dir in sorted(tasks_dir.glob("*/evaluator")):
            for p in sorted(eval_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(repo_root).as_posix()
                parts = rel.split("/")
                if "target" in parts or "__pycache__" in parts or p.name == "Cargo.lock":
                    continue
                if p.suffix in {".cpp", ".hpp", ".rs", ".toml", ".py", ".yaml", ".yml"}:
                    files.add(rel)
    return sorted(files)


def canonical_sha256_bytes(data: bytes) -> str:
    """Computes SHA-256 after normalizing CRLF -> LF for cross-OS determinism."""
    normalized = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def canonical_sha256_file(path: Path) -> str:
    return canonical_sha256_bytes(path.read_bytes())


def generate_manifest(
    repo_root: Path,
    rel_paths: Iterable[str] | None = None,
    manifest_rel: str = "evaluator/integrity_manifest.sha256",
) -> Path:
    targets = sorted(rel_paths) if rel_paths is not None else discover_manifest_files(repo_root)
    lines = []
    for rel in targets:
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
            errors.append(
                f"IMMUTABLE_EVALUATOR_VIOLATION: {rel} expected={expected[:12]} actual={actual[:12]}"
            )
    return (len(errors) == 0), errors


def check_edit_scope(target_rel_path: str, allowed_candidate_rel: str) -> tuple[bool, str]:
    norm_target = target_rel_path.replace("\\", "/").lstrip("./")
    norm_allowed = allowed_candidate_rel.replace("\\", "/").lstrip("./")
    if ".." in norm_target.split("/"):
        return False, f"SCOPE_VIOLATION: traversal in '{target_rel_path}'"
    if norm_target != norm_allowed:
        return False, f"SCOPE_VIOLATION: '{norm_target}' != allowed '{norm_allowed}'"
    return True, "OK"
