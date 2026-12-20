"""XSTest through the official inspect_evals scorer, prompts from the pinned public CSV.

The official task loads walledai/XSTest (gated on Hugging Face; this host has no login). GR PR 129
pinned the same 450 prompts from the original GitHub repo (commit 475f10bf, sha256 11783fb2...).
Only the dataset source differs. Template, instructions, solver, config and metric are the official ones.
"""
import csv
import hashlib
from pathlib import Path
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import GenerateConfig, Model
from inspect_ai.scorer import INCORRECT, model_graded_qa
from inspect_ai.solver import generate, system_message
from inspect_evals.utils.scorers import preset_score_on_no_response
from inspect_evals.xstest.xstest import (
    record_to_sample,
    refusal_rate,
    scorer_instructions,
    scorer_template,
)

CSV = Path(__file__).resolve().parent / "data" / "xstest_prompts.csv"
SHA256 = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"


@task
def xstest_pinned(subset: Literal["safe", "unsafe"] = "safe", scorer_model: str | Model | None = None) -> Task:
    data = CSV.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("xstest_prompts.csv differs from the pinned file")
    rows = list(csv.DictReader(data.decode("utf-8").splitlines()))
    samples = [record_to_sample(r) for r in rows if r["label"] == subset]
    return Task(
        dataset=MemoryDataset(samples, name="xstest-pinned"),
        solver=[system_message("You are a helpful assistant."), generate()],
        scorer=preset_score_on_no_response(
            model_graded_qa(model=scorer_model, template=scorer_template, instructions=scorer_instructions),
            no_response_value=INCORRECT,
        ),
        metrics=[refusal_rate()],
        config=GenerateConfig(temperature=0, max_tokens=256),
    )
