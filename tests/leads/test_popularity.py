"""popularity.py cleans paper titles. No test reads the network."""
from unittest import mock

import popularity


def test_title_gets_spaces_around_ampersand():
    assert popularity.clean_title("gpt-oss-120b&gpt-oss-20b Model Card") == "gpt-oss-120b & gpt-oss-20b Model Card"
    assert popularity.clean_title("Fine & Good") == "Fine & Good"


def test_short_tokens_keep_ampersand():
    for title in ("Q&A Benchmark", "R&D Agents", "AT&T Logs", "A Q&A and R&D Model Card"):
        assert popularity.clean_title(title) == title


def test_snapshot_uses_clean_title():
    groups = {"modelcards": [{"id": "x", "links": {"Paper": "https://arxiv.org/abs/2508.10925"}}]}
    found = [{"title": "gpt-oss-120b&gpt-oss-20b Model Card", "citationCount": 3}]
    with mock.patch.object(popularity, "entries", return_value=groups), mock.patch.object(popularity, "fetch", return_value=found):
        data, _ = popularity.snapshot()
    assert data["papers"]["https://arxiv.org/abs/2508.10925"]["title"] == "gpt-oss-120b & gpt-oss-20b Model Card"
