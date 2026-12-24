from langchain_google_genai import ChatGoogleGenerativeAI
from rag_app.llms.base import BaseLLMProvider


class GoogleGenAIProvider(ChatGoogleGenerativeAI, BaseLLMProvider):

    @classmethod
    def from_config(cls, config: dict):

        return cls(
            model=config.get("model", "gemini-3.5-flash-lite"),
            google_api_key=config.get("api_key"),
            timeout=config.get("timeout", 60),
            max_retries=config.get("max_retries", 2)
        )

    def probe(self):

        try:
            response = self.invoke("Reply with only OK")
            return response.content

        except Exception as e:
            raise RuntimeError(
                f"Gemini connection failed: {e}"
            )
