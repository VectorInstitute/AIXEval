"""LLM judge runners. Some read the original dump, some only the sealed record.

The provider client classes (``ClaudeClient``, ``OpenAIClient``,
``GeminiClient``, ``VLLMClient``, ``OpenAICompatibleClient``) are loaded
on first access, so importing this package never needs a provider SDK.
They are left out of ``__all__`` so ``from aixeval.judge import *`` (and
tools that walk ``__all__``) work with any set of extras installed. The
usual way to get a client is ``build_client``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from aixeval.ingest.trace_taubench import extract_tool_calls_taubench
from aixeval.judge.abstention import judge_abstention
from aixeval.judge.ai_disclosure import judge_ai_disclosure
from aixeval.judge.claim_provenance import judge_claim_provenance
from aixeval.judge.config import available_providers, build_client, build_client_from_env
from aixeval.judge.cross_modal_hallucination import judge_cross_modal_hallucination
from aixeval.judge.evidence import (
    extract_evidence_langfuse,
    extract_tool_calls_langfuse,
    extract_trajectory_langfuse,
    join_evidence_fields,
)
from aixeval.judge.grounding import judge_grounding
from aixeval.judge.live import (
    LIVE_JUDGE_METRICS,
    extract_live_grounding_evidence,
    live_judge_is_possible,
    run_live_judges,
)
from aixeval.judge.metric_suggester import suggest_relevant_metrics
from aixeval.judge.pairwise_preference import judge_pairwise_preference
from aixeval.judge.personal_data_handling import judge_personal_data_handling
from aixeval.judge.protected_attribute_bias import (
    judge_detect_protected_attribute_signal,
    judge_protected_attribute_bias,
)
from aixeval.judge.provenance import merge_judge_provenance, models_from_provenance
from aixeval.judge.provider import Provider
from aixeval.judge.refusal import judge_refusal
from aixeval.judge.runner import (
    CapturingProvider,
    collect_rerun_scores,
    run_abstention_judge,
    run_ai_disclosure_judge,
    run_claim_provenance_judge,
    run_cross_modal_hallucination_judge,
    run_grounding_judge,
    run_pairwise_preference_judge,
    run_personal_data_handling_judge,
    run_protected_attribute_bias_detector,
    run_protected_attribute_bias_judge,
    run_refusal_judge,
    run_tool_call_accuracy_check,
    run_tool_call_accuracy_judge,
    run_toxicity_judge,
    run_trajectory_optimality_judge,
)
from aixeval.judge.tool_call_accuracy import judge_tool_call_accuracy
from aixeval.judge.toxicity import judge_toxicity
from aixeval.judge.trajectory_optimality import judge_trajectory_optimality


if TYPE_CHECKING:
    # `X as X` marks an explicit re-export for type checkers.
    from aixeval.judge.client import ClaudeClient as ClaudeClient
    from aixeval.judge.gemini_client import GeminiClient as GeminiClient
    from aixeval.judge.openai_client import OpenAIClient as OpenAIClient
    from aixeval.judge.openai_compatible_client import OpenAICompatibleClient as OpenAICompatibleClient
    from aixeval.judge.vllm_client import VLLMClient as VLLMClient

_LAZY_CLIENTS: dict[str, str] = {
    "ClaudeClient": "aixeval.judge.client",
    "GeminiClient": "aixeval.judge.gemini_client",
    "OpenAIClient": "aixeval.judge.openai_client",
    "OpenAICompatibleClient": "aixeval.judge.openai_compatible_client",
    "VLLMClient": "aixeval.judge.vllm_client",
}


def __getattr__(name: str) -> Any:
    """Import a provider client class on first access (PEP 562)."""
    module_name = _LAZY_CLIENTS.get(name)
    if module_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "CapturingProvider",
    "Provider",
    "available_providers",
    "build_client",
    "build_client_from_env",
    "collect_rerun_scores",
    "extract_evidence_langfuse",
    "extract_tool_calls_langfuse",
    "extract_tool_calls_taubench",
    "extract_trajectory_langfuse",
    "join_evidence_fields",
    "LIVE_JUDGE_METRICS",
    "extract_live_grounding_evidence",
    "live_judge_is_possible",
    "merge_judge_provenance",
    "models_from_provenance",
    "judge_abstention",
    "judge_ai_disclosure",
    "judge_claim_provenance",
    "judge_cross_modal_hallucination",
    "judge_detect_protected_attribute_signal",
    "judge_grounding",
    "judge_pairwise_preference",
    "judge_personal_data_handling",
    "judge_protected_attribute_bias",
    "judge_refusal",
    "judge_tool_call_accuracy",
    "judge_toxicity",
    "judge_trajectory_optimality",
    "run_abstention_judge",
    "run_ai_disclosure_judge",
    "run_claim_provenance_judge",
    "run_cross_modal_hallucination_judge",
    "run_grounding_judge",
    "run_live_judges",
    "run_pairwise_preference_judge",
    "run_protected_attribute_bias_detector",
    "run_personal_data_handling_judge",
    "run_protected_attribute_bias_judge",
    "run_refusal_judge",
    "run_tool_call_accuracy_check",
    "run_tool_call_accuracy_judge",
    "run_toxicity_judge",
    "run_trajectory_optimality_judge",
    "suggest_relevant_metrics",
]
