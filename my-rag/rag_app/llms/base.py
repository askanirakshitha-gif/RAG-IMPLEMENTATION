from abc import ABC, abstractmethod
from typing import Any


class BaseLLMProvider(ABC):
    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]):
        """Instantiate an LLM provider from a configuration dictionary."""
        raise NotImplementedError
