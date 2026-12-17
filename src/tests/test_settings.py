"""Check that the query model and the eval judge model are read from the environment."""

from app.config.settings import Settings


def test_settings_read_values_from_env_file(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_JUDGE_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_JUDGE_MODEL=file-judge\nPOSTGRES_PASSWORD=ignored\n")

    settings = Settings(_env_file=env_file)

    assert settings.gemini_judge_model == "file-judge"


def test_agents_wait_out_every_retry_of_a_model_call() -> None:
    """An agent that stops waiting while the RAG is still retrying pays for a lost answer."""
    settings = Settings(_env_file=None)
    tries = settings.generation_retry_attempts
    waits = sum(
        min(settings.generation_retry_base_s * 2**n, settings.generation_retry_max_s)
        for n in range(tries - 1)
    )
    worst = tries * settings.generation_timeout_ms / 1000 + waits

    assert worst < settings.rag_read_timeout_seconds < settings.agent_worker_timeout_seconds


def test_latency_defaults() -> None:
    """Questions are embedded near the user, and a slow passage check is not cut off early."""
    settings = Settings(_env_file=None)

    assert settings.embedding_location == "asia-south1"
    assert settings.agent_grade_timeout_ms == 20_000
