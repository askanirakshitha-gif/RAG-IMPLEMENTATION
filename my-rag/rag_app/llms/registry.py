
from rag_app.llms.google_genai import GoogleGenAIProvider

_llm_instance = None

LLM_REGISTRY = {
    "google_genai": GoogleGenAIProvider
}


def get_llm(settings):

    global _llm_instance

    if _llm_instance is None:

        provider = LLM_REGISTRY.get(settings.llm_provider)

        if provider is None:
            raise ValueError(
                f"Unsupported LLM provider: {settings.llm_provider}"
            )

        _llm_instance = provider.from_config(
            settings.llm_config
        )

    return _llm_instance
