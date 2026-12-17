"""Build the agents' Gemini models (Vertex AI or an API key), as the RAG does.

The agents may not import `app.rag`, so both go through `app.config.gemini.build_gemini`. Every
call thinks at `low` (owner, 2026-12-06).
"""

from google.genai import types
from llama_index.core.llms import LLM

from agents.llm.client import FallbackLlm, GeminiJson
from agents.llm.schemas import ResearchModels
from app.config.gemini import build_gemini
from app.config.settings import Settings


def build_models(settings: Settings) -> ResearchModels:
    """Return the grader model (small), the answer model, and the passage-grading model.

    With MODEL_FALLBACK each one falls back to another when the provider is out.
    """
    grader = settings.agent_grader_model or settings.gemini_summary_model
    writer = settings.agent_answer_model or settings.gemini_model
    small = GeminiJson(_gemini(settings, grader), grader, settings)
    large = GeminiJson(_gemini(settings, writer), writer, settings)
    judging = passage_grader_model(settings)
    limit = settings.agent_grade_timeout_ms
    judge = GeminiJson(_gemini(settings, judging, limit), judging, settings)
    if settings.model_fallback and grader != writer:
        other = small if judging != grader else large
        return ResearchModels(
            FallbackLlm(small, large), FallbackLlm(large, small), FallbackLlm(judge, other)
        )
    return ResearchModels(small, large, judge)


def passage_grader_model(settings: Settings) -> str:
    """Return the model that grades passages: the answer model unless one is named for it."""
    return settings.agent_passage_grader_model or settings.gemini_model


def _gemini(settings: Settings, model: str, timeout_ms: int | None = None) -> LLM:
    """Return a Gemini chat model with the output cap and thinking level set."""
    config = types.GenerateContentConfig(
        max_output_tokens=settings.agent_max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    return build_gemini(settings, model, config, timeout_ms)
