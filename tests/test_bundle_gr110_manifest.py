"""MANIFEST of bundles/gr110-inspect-subset: sha256 values match files; bad manifests fail clearly."""
import hashlib
import json
from pathlib import Path

import pytest

BUNDLE = Path(__file__).resolve().parents[1] / "bundles" / "gr110-inspect-subset"


def check(manifest_path: Path) -> list[str]:
    """Return the files whose sha256 differs or are missing. Raises ValueError on a bad manifest."""
    try:
        m = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"malformed manifest: {e}") from e
    files = m.get("files") if isinstance(m, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError("manifest has no files")
    bad = []
    for rel, digest in files.items():
        p = manifest_path.parent / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad


def test_real_bundle_matches():
    assert check(BUNDLE / "MANIFEST.json") == []
    m = json.loads((BUNDLE / "MANIFEST.json").read_text())
    assert m["inspect_ai"] == "0.3.297" and "@sha256:" in m["base_image"]
    assert "@sha256:" in (BUNDLE / "Dockerfile").read_text()


def test_empty_files(tmp_path):
    (tmp_path / "M.json").write_text('{"files": {}}')
    with pytest.raises(ValueError):
        check(tmp_path / "M.json")


def test_zero_count_empty_file(tmp_path):
    (tmp_path / "a").write_bytes(b"")
    (tmp_path / "M.json").write_text(json.dumps({"files": {"a": hashlib.sha256(b"").hexdigest()}}))
    assert check(tmp_path / "M.json") == []


def test_malformed(tmp_path):
    (tmp_path / "M.json").write_text('{"files": {"a": ')
    with pytest.raises(ValueError):
        check(tmp_path / "M.json")
    (tmp_path / "M.json").write_text("[]")
    with pytest.raises(ValueError):
        check(tmp_path / "M.json")


def test_special_tokens_and_mismatch(tmp_path):
    text = "<|im_start|>system\n</think> <|endoftext|>"
    (tmp_path / "a").write_text(text)
    good = hashlib.sha256(text.encode()).hexdigest()
    (tmp_path / "M.json").write_text(json.dumps({"files": {"a": good, "gone": good}}))
    assert check(tmp_path / "M.json") == ["gone"]
    (tmp_path / "a").write_text(text + "x")
    assert check(tmp_path / "M.json") == ["a", "gone"]
