"""
LLM Adapter — structural subtyping via Protocol.

Defines the minimal interface that any LLM provider (Anthropic, OpenAI,
or future providers) must satisfy. Uses Python's ``Protocol`` for
structural subtyping (duck typing) rather than ABC inheritance, so
any class that implements ``complete()`` is a valid adapter without
explicit registration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class Message:
    """
    A single message in a conversation turn.

    Attributes:
        role:    One of 'system', 'user', 'assistant'.
        content: The text content of the message.
    """

    role: str
    content: str


@dataclass(frozen=True, slots=True)
class CompletionResult:
    """
    The result of an LLM completion call.

    Attributes:
        content:          The generated text.
        model:            Model identifier that produced the response.
        input_tokens:     Number of input tokens consumed.
        output_tokens:    Number of output tokens generated.
        finish_reason:    Why the model stopped (e.g. 'stop', 'max_tokens').
        latency_ms:       Round-trip latency in milliseconds.
    """

    content: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"
    latency_ms: float = 0.0


@runtime_checkable
class LLMAdapter(Protocol):
    """
    Structural interface for LLM provider adapters.

    Any class that implements ``complete()`` and exposes a ``provider``
    property satisfies this protocol — no inheritance required.

    This enables zero-coupling addition of new providers: implement the
    two members, and the class is automatically a valid ``LLMAdapter``.
    """

    @property
    def provider(self) -> str:
        """Provider identifier (e.g. 'anthropic', 'openai')."""
        ...

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> CompletionResult:
        """
        Send a completion request to the LLM.

        Args:
            messages:    Ordered conversation messages.
            temperature: Sampling temperature (0.0 = deterministic).
            max_tokens:  Maximum tokens in the response.

        Returns:
            A ``CompletionResult`` with the generated text and metadata.

        Raises:
            LLMConnectionError: If the provider is unreachable.
            LLMRateLimitError:  If the provider rate-limits the request.
            LLMError:           For other provider-side failures.
        """
        ...
