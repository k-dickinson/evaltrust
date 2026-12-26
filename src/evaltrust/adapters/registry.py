"""Adapter registry and auto-detection.

Adapters are tried most-specific first (a recognised tool) and fall back to the
generic shapes. Detection is structural, so renaming a file never fools it. An
unrecognised shape fails loudly rather than being silently mis-parsed.
"""

from __future__ import annotations

from typing import Protocol

from ..core.schema import EvalData
from .deepeval import DeepEvalAdapter
from .generic import GenericRecordsAdapter, NativeNestedAdapter
from .helm import HelmAdapter
from .inspect_ai import InspectAdapter
from .langfuse import LangfuseAdapter
from .langsmith import LangSmithAdapter
from .lighteval import LightevalAdapter
from .mlflow_evaluate import MlflowEvaluateAdapter
from .openevals import OpenEvalsAdapter
from .phoenix import PhoenixAdapter
from .promptfoo import PromptfooAdapter
from .ragas import RagasAdapter


class Adapter(Protocol):
    source_format: str

    def detect(self, raw) -> bool: ...
    def parse(self, raw) -> EvalData: ...


class UnknownFormatError(ValueError):
    """Raised when no adapter recognises the input."""


# Order matters: specific formats before generic fallbacks. In particular the
# Inspect adapter must precede GenericRecordsAdapter, which would otherwise claim
# an Inspect log via its "samples" record list.
REGISTRY: list[Adapter] = [
    PromptfooAdapter(),
    DeepEvalAdapter(),
    # Check the whole array for mixed annotations before first-row detectors.
    PhoenixAdapter(),
    OpenEvalsAdapter(),
    InspectAdapter(),
    LangfuseAdapter(),
    LangSmithAdapter(),
    RagasAdapter(),
    HelmAdapter(),
    MlflowEvaluateAdapter(),
    LightevalAdapter(),
    NativeNestedAdapter(),
    GenericRecordsAdapter(),
]


def detect_adapter(raw) -> Adapter:
    for adapter in REGISTRY:
        if adapter.detect(raw):
            return adapter
    raise UnknownFormatError(
        "Could not recognise this evaluation format. EvalTrust looked for "
        "promptfoo results, a DeepEval test-results export, Langfuse scores, "
        "a HELM per_instance_stats.json, a Lighteval per-sample details "
        "export, a nested {\"examples\": [...]} structure, or a list of "
        "records with model/score fields. Provide "
        "per-example scores in one of those shapes, or a CSV."
    )
