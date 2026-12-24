
from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict):
        pass
