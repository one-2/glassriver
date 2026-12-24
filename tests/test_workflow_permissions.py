"""Least privilege for GitHub workflows: read-only token by default, secrets only in step env or with."""
import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = sorted((Path(__file__).resolve().parent.parent / ".github" / "workflows").glob("*.yml"))
SECRET = re.compile(r"\$\{\{[^}]*\bsecrets\.[A-Za-z_]\w*")


def load(text):
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise ValueError("workflow is not a mapping")
    return doc


def write_scopes(perms):
    """Return the write scopes in a permissions value (string or mapping)."""
    if perms == "write-all":
        return ["write-all"]
    if isinstance(perms, dict):
        return [k for k, v in perms.items() if v == "write"]
    return []


def secret_paths(node, path=()):
    """Yield the path of every string that references secrets.X."""
    if isinstance(node, str):
        if SECRET.search(node):
            yield path
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from secret_paths(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from secret_paths(v, path + (i,))


def bad_secret_paths(doc):
    """Secret references outside a step `env` or `with` mapping."""
    def ok(p):
        return len(p) >= 5 and p[0] == "jobs" and p[2] == "steps" and isinstance(p[3], int) and p[4] in ("env", "with")
    return [p for p in secret_paths(doc) if not ok(p)]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_least_privilege(path):
    doc = load(path.read_text())
    assert "permissions" in doc, "workflow-level permissions missing"
    assert write_scopes(doc["permissions"]) == []
    assert bad_secret_paths(doc) == []


def test_workflows_exist():
    assert len(WORKFLOWS) >= 10


# Edge cases of the helpers.
def test_empty_file_is_rejected():
    with pytest.raises(ValueError):
        load("")


def test_malformed_yaml_is_rejected():
    with pytest.raises(yaml.YAMLError):
        load("jobs: [unclosed\n  a: : b")


def test_no_jobs_has_no_secret_refs():
    assert bad_secret_paths(load("permissions: {}\n")) == []


def test_zero_write_scopes():
    assert write_scopes({}) == []
    assert write_scopes({"contents": "read"}) == []
    assert write_scopes("write-all") == ["write-all"]
    assert write_scopes({"contents": "write", "issues": "read"}) == ["contents"]


def test_secret_in_workflow_env_is_flagged():
    doc = load("env:\n  K: ${{ secrets.K }}\njobs:\n  j:\n    steps:\n      - run: echo\n")
    assert bad_secret_paths(doc) == [("env", "K")]


def test_secret_in_step_env_and_with_is_allowed():
    doc = load(
        "jobs:\n  j:\n    steps:\n"
        "      - env:\n          K: ${{ secrets.K }}\n        run: x\n"
        "      - uses: a/b@v1\n        with:\n          token: ${{ secrets.T }}\n"
    )
    assert bad_secret_paths(doc) == []


def test_secret_in_run_is_flagged():
    doc = load("jobs:\n  j:\n    steps:\n      - run: echo ${{ secrets.K }}\n")
    assert bad_secret_paths(doc) == [("jobs", "j", "steps", 0, "run")]


def test_special_tokens_in_text_are_not_secrets():
    doc = load("jobs:\n  j:\n    steps:\n      - run: echo '<|im_end|> secrets.K ${{ github.token }}'\n")
    assert bad_secret_paths(doc) == []
