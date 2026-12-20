"""The shared JSON Schema of the data that glassriver, glassbay and the glassbay MCP server exchange.

This file is the single source. `python -m glassriver.contract` writes contract/glassbay.schema.json.
Do not edit that file by hand. glassriver CI and glassbay CI read it:

- glassriver: the `cards` stage output matches `result`, and glassbay `staging` accepts it.
- glassbay: tests/test_contract.py checks catalogs.json and the MCP tool outputs against it.

For a change that a consumer can reject (a new role, a new required field), change glassbay to accept
it first, then change this file.
"""

from __future__ import annotations

import json
from pathlib import Path

from .cards import ROLES

PATH = Path(__file__).resolve().parents[1] / "contract" / "glassbay.schema.json"

STR = {"type": "string"}
TEXT = {"type": "string", "minLength": 1}
NULL_STR = {"type": ["string", "null"]}
STRINGS = {"type": "array", "items": STR}


def ref(name: str) -> dict:
    return {"$ref": f"#/$defs/{name}"}


def obj(properties: dict, required: list[str] | None = None) -> dict:
    """A closed object. All properties are required unless `required` names fewer."""
    return {"type": "object", "additionalProperties": False, "properties": properties,
            "required": list(properties) if required is None else required}


# One per-model result: catalogs/_results/<catalog>/<id>.json in glassbay, `results` in catalogs.json,
# and the rows of the results tables. cards.record() writes it.
RESULT = obj({
    "role": {"enum": list(ROLES)},
    # `canonical` is optional: the merged spelling of the model name. The producer omits it when it equals `name`.
    # `name` keeps the original spelling.
    "model": obj({"name": TEXT, "provider": NULL_STR, "hf_id": NULL_STR, "canonical": TEXT}, ["name"]),
    "dataset": obj({"task_id": TEXT, "id": NULL_STR, "revision": NULL_STR}, ["task_id"]),
    "metric": TEXT,
    "value": {"type": "number"},
    "unit": NULL_STR,
    "higher_is": {"enum": ["better", "worse", "neither"]},
    "n": {"type": ["integer", "null"], "minimum": 1},
    "n_unit": NULL_STR,
    "spread": {**obj({"type": {"enum": ["ci95", "sd", "se", "range"]}, "low": {"type": "number"}, "high": {"type": "number"}}),
               "type": ["object", "null"]},
    "spread_note": NULL_STR,
    "setting": NULL_STR,
    "judge": NULL_STR,
    "date": NULL_STR,
    "source": obj({"url": {"type": "string", "pattern": "^https://"}, "name": NULL_STR, "user": NULL_STR}, ["url"]),
    "locator": TEXT,
    "notes": NULL_STR,
}, ["role", "model", "dataset", "metric", "value", "source", "locator"])

# One catalogue entry as catalogs.json holds it and as the MCP tool get_entry returns it.
# The values inside `details` follow catalogs/spec.json, which glassbay owns.
ENTRY_REQUIRED = {
    "version": {"const": "1.0"},
    "catalog": TEXT,
    "id": TEXT,
    "name": TEXT,
    "kind": TEXT,
    "type": TEXT,
    "added": TEXT,
    "params": {"type": ["integer", "null"]},
    "base_model": NULL_STR,
    "base_model_url": NULL_STR,
    "license": NULL_STR,
    "tags": STRINGS,
    "behavior": TEXT,
    "setup": TEXT,
    "evidence": TEXT,
    "limitation": TEXT,
    "links": {"type": "object", "additionalProperties": STR},
    "details": {"type": "object"},
    "inference": STRINGS,       # added by glassbay scripts/build.py
    "inference_base": STRINGS,  # added by glassbay scripts/build.py
}
ENTRY_OPTIONAL = {
    "subjects": {"type": ["array", "null"]},
    "swarm": {"type": ["object", "null"]},
    "source": {"type": ["object", "null"]},
    "checked": NULL_STR,
    "license_name": NULL_STR,
    "license_link": NULL_STR,
    "new_version": NULL_STR,
}

DEFS = {
    "result": RESULT,
    "results": {"type": "array", "minItems": 1, "items": ref("result")},
    "entry": obj({**ENTRY_REQUIRED, **ENTRY_OPTIONAL}, list(ENTRY_REQUIRED)),
    # An auto-extracted entry that no person checked: an entry plus a required `tier`.
    # `tier` is required (glassbay catalogs/spec.json `tier.values`). No person checked it, so `checked` is null or absent.
    # `description` (GB 237, optional): one sentence that a local model wrote (GR 144). Only a candidate has it.
    "candidate": obj({**ENTRY_REQUIRED, **ENTRY_OPTIONAL, "tier": {"enum": ["candidate", "uncertain"]}, "checked": {"type": "null"},
                     "description": {"type": "string", "minLength": 1, "maxLength": 320}},
                     [*ENTRY_REQUIRED, "tier"]),
    # _site/catalogs.json: the input of the site pages, the local server and the MCP server.
    "catalogs": obj({
        "spec": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["title", "kinds", "fields", "filters"],
            "properties": {"title": TEXT, "kinds": {"type": "object"}, "fields": {"type": "object"}, "filters": STRINGS}}},
        "size_buckets": {"type": "array"},
        "enums": {"type": "object"},
        "entries": {"type": "object", "additionalProperties": {"type": "array", "items": ref("entry")}},
        "results": {"type": "object", "additionalProperties": ref("results")},
        # optional: {catalogue: [candidate, ...]}, kept apart from `entries`
        "candidates": {"type": "object", "additionalProperties": {"type": "array", "items": ref("candidate")}},
    }, ["spec", "size_buckets", "enums", "entries", "results"]),
    # MCP tool outputs.
    "search_output": {"type": "array", "items": obj({
        "catalog": TEXT, "id": TEXT, "name": TEXT, "kind": TEXT, "tags": STRINGS, "behavior": TEXT,
        "links": {"type": "object", "additionalProperties": STR}, "page": {"type": "string", "pattern": "^https://"}})},
    "tags_output": {"type": "array", "items": obj({"tag": TEXT, "count": {"type": "integer", "minimum": 1}})},
    "validate_output": obj({"valid": {"type": "boolean"}, "error": STR}, ["valid"]),
    "propose_output": obj({"valid": {"type": "boolean"}, "error": STR, "dry_run": {"type": "boolean"},
                           "pull_request": STR}, ["valid"]),
    "error_output": obj({"error": STR}),
}

# MCP tool name -> the definition of its output. A new or removed tool is a contract change.
MCP_TOOLS = {"search": "search_output", "get_entry": "entry", "list_tags": "tags_output",
             "validate_entry": "validate_output", "propose_entry": "propose_output"}


def schema() -> dict:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$comment": "Generated by glassriver/contract.py in one-2/glassriver. Do not edit.",
            "x-mcp-tools": MCP_TOOLS, "$defs": DEFS}


def render() -> str:
    return json.dumps(schema(), indent=1) + "\n"


if __name__ == "__main__":
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(render())
    print(f"Wrote {PATH}")
