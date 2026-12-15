"""GET /health — liveness probe."""

from fastapi import APIRouter

from engine.config import get_settings

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Liveness probe")
async def health_check() -> dict[str, object]:
    """Returns service status, active LLM metadata, and configured breaker thresholds."""
    settings = get_settings()
    provider = settings.llm_provider.lower()
    model = (
        settings.gemini_model
        if provider == "gemini"
        else settings.groq_model
        if provider == "groq"
        else settings.openai_model
        if provider == "openai"
        else settings.anthropic_model
        if provider == "anthropic"
        else "mock"
    )
    return {
        "status": "ok",
        "version": "0.1.0",
        "service": "agentic-circuit-breaker-engine",
        "llm_provider": provider,
        "llm_model": model,
        "config": {
            "similarity_half_open": settings.similarity_half_open,
            "similarity_open": settings.similarity_open,
            "similarity_window": settings.similarity_window,
            "recursion_limit": settings.recursion_limit,
            "enable_web_tools": settings.enable_web_tools,
        },
    }
