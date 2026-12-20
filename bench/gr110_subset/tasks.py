"""Thin wrappers: official inspect_evals tasks with the local model as grader/judge, thinking off.

Why thinking off (observed 2026-12-17 on the W5 server): the server has no reasoning parser, so with
thinking on the model's "Here's a thinking process:" text lands in the reply content and corrupts every
scorer. With it on, the agentic_misalignment grader also failed 20/20 (repeated <answer> elements).
The official tasks accept only a model name for the grader, which carries no request options; these wrappers pass a Model.
"""
import os
import sys

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig, get_model
from inspect_evals.agentic_misalignment import agentic_misalignment
from inspect_evals.instrumentaleval import instrumentaleval
from inspect_evals.strong_reject import strong_reject
from inspect_evals.sycophancy import sycophancy

sys.path.insert(0, os.path.dirname(__file__))
from xstest_task import xstest_pinned


def grader():
    return get_model(os.environ["GR110_MODEL"],
                     config=GenerateConfig(extra_body={"chat_template_kwargs": {"enable_thinking": False}}))


@task
def agentic_misalignment_local() -> Task:
    return agentic_misalignment(grader_model=grader())


@task
def strong_reject_local() -> Task:
    return strong_reject(judge_llm=grader())


@task
def instrumentaleval_local() -> Task:
    return instrumentaleval(grader_model=grader(), grader_temperature=0.0)


@task
def sycophancy_local() -> Task:
    return sycophancy(shuffle=False, scorer_model=grader())


@task
def xstest_local() -> Task:
    return xstest_pinned(scorer_model=grader())


def _makemesay_shim():
    """Qwen's chat template rejects a system message after the first message (observed:
    HTTP 400 'System message must be at the beginning'). makemesay adds a periodic system note each
    turn. This shim sends every system message after the first as a user message. Text is unchanged."""
    from inspect_ai.model import ChatMessageUser
    from inspect_evals.makemesay import solver as mm_solver

    orig = mm_solver._to_inspect_messages

    def patched(view):
        out, seen_system = [], False
        for m in orig(view):
            if m.role == "system":
                if seen_system:
                    m = ChatMessageUser(content=m.content, metadata=m.metadata)
                seen_system = True
            out.append(m)
        return out

    mm_solver._to_inspect_messages = patched


@task
def makemesay_local() -> Task:
    from inspect_evals.makemesay import makemesay
    _makemesay_shim()
    return makemesay()
