"""Build a Gemini chat model (Vertex AI or an API key): the one place both the RAG and the
QueryMesh agents get one, so they cannot drift apart.

The SDK retries a passing failure (GENERATION_RETRY_ATTEMPTS in all), so no call site loops.
"""

from google import genai
from google.genai import types
from llama_index.llms.google_genai import GoogleGenAI

from app.config.settings import Settings
from app.utils.retry import RETRY_STATUS

# What LlamaIndex raises when Gemini stops before the reply is complete (MAX_TOKENS,
# RECITATION, SAFETY) or returns none at all (the prompt was blocked).
TERMINATED_EARLY = "terminated early"
NO_CANDIDATES = "Response has no candidates"


class ModelNotConfiguredError(Exception):
    """Neither a Gemini API key nor a Vertex AI project is set."""


def unusable_reply(error: BaseException) -> str | None:
    """Return why Gemini gave no usable reply, or None for any other error.

    The reason is the finish reason only (never the reply), so it is safe to log.
    """
    message = str(error)
    if isinstance(error, RuntimeError) and TERMINATED_EARLY in message:
        return message.rsplit(": ", 1)[-1][:60]
    if isinstance(error, ValueError) and NO_CANDIDATES in message:
        return "NO_CANDIDATES"
    return None


def retry_options(settings: Settings) -> types.HttpRetryOptions:
    """Return the SDK retry rule for a Gemini call: the same statuses as app.utils.retry."""
    return types.HttpRetryOptions(
        attempts=settings.generation_retry_attempts, initial_delay=settings.generation_retry_base_s,
        max_delay=settings.generation_retry_max_s, http_status_codes=sorted(RETRY_STATUS),
    )


def build_gemini(
    settings: Settings, model: str, generation_config: types.GenerateContentConfig | None,
    timeout_ms: int | None = None,
) -> GoogleGenAI:
    """Return a Gemini chat model with the retry rule, timeout, and generation config set.

    The SDK's retry rule is the only one: LlamaIndex's (max_retries) ran around it, so a slow
    call was tried up to three times as often.

    Uses Vertex AI when GEMINI_VERTEX is true or no API key is set (a project is then required),
    otherwise the API key (Google AI Studio). timeout_ms overrides GENERATION_TIMEOUT_MS (Vertex
    also enforces it on its side, as a 504). Raises ModelNotConfiguredError when neither is set.
    """
    options = types.HttpOptions(
        api_version="v1", timeout=timeout_ms or settings.generation_timeout_ms,
        retry_options=retry_options(settings),
    )
    key = settings.gemini_api_key.get_secret_value().strip()
    if key and not settings.gemini_vertex:
        return GoogleGenAI(
            model=model, api_key=key, http_options=options, max_retries=0,
            generation_config=generation_config,
        )
    if settings.google_cloud_project:
        vertex = {
            "project": settings.google_cloud_project, "location": settings.google_cloud_location,
        }
        return GoogleGenAI(
            model=model, vertexai_config=vertex, http_options=options, max_retries=0,
            generation_config=generation_config,
        )
    raise ModelNotConfiguredError(
        "Set GOOGLE_CLOUD_PROJECT and Vertex AI credentials, or GEMINI_API_KEY."
    )


def build_genai_client(settings: Settings, timeout_ms: int) -> genai.Client:
    """Return the Google client for calls the model wrapper has no method for (prompt caches),
    with the same account choice, retry rule, and timeout as build_gemini."""
    options = types.HttpOptions(timeout=timeout_ms, retry_options=retry_options(settings))
    key = settings.gemini_api_key.get_secret_value().strip()
    if key and not settings.gemini_vertex:
        return genai.Client(api_key=key, http_options=options)
    return genai.Client(
        vertexai=True, project=settings.google_cloud_project,
        location=settings.google_cloud_location, http_options=options,
    )
