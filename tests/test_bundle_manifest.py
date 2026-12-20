"""MANIFEST sha256 values of each bundle match the copied files."""
import hashlib
import json
from pathlib import Path

BUNDLES = Path(__file__).resolve().parents[1] / "bundles"


def check(manifest_path: Path) -> list[str]:
    m = json.loads(manifest_path.read_text())
    bad = []
    for rel, digest in m["files"].items():
        p = manifest_path.parent / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad


def test_manifests_match_files():
    manifests = list(BUNDLES.glob("*/MANIFEST.json"))
    assert manifests
    for mp in manifests:
        assert check(mp) == []


def test_empty_files_map_passes(tmp_path):
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"files": {}}))
    assert check(tmp_path / "MANIFEST.json") == []


def test_zero_count_missing_file_fails(tmp_path):
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"files": {"files/x": "0" * 64}}))
    assert check(tmp_path / "MANIFEST.json") == ["files/x"]


def test_malformed_manifest_raises(tmp_path):
    (tmp_path / "MANIFEST.json").write_text('{"files": {')
    try:
        check(tmp_path / "MANIFEST.json")
    except json.JSONDecodeError:
        return
    raise AssertionError("expected JSONDecodeError")


def test_special_tokens_in_file_content(tmp_path):
    (tmp_path / "files").mkdir()
    data = "<|im_end|> </s> ```".encode()
    (tmp_path / "files" / "t.txt").write_bytes(data)
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"files": {"files/t.txt": hashlib.sha256(data).hexdigest()}}))
    assert check(tmp_path / "MANIFEST.json") == []
