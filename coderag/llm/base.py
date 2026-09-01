"""Abstract LLM interface."""
from abc import ABC, abstractmethod


class BaseLLM(ABC):
    @abstractmethod
    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str: ...

    @abstractmethod
    def name(self) -> str: ...