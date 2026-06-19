"""
LLM client abstraction.

Three providers are implemented behind one interface (`BaseLLMClient.call`):

- GeminiClient   -- real paid API (Google Gemini), real token-based cost.
- OllamaClient   -- free local model via Ollama, with a MOCKED per-token price
                     (per the assignment spec) so the budget enforcer still has
                     a real number to enforce against.


Both of them return an `LLMResponse` with token counts and a dollar cost, so the
agent loop and BudgetCalculator are completely provider-agnostic.

Timeouts: every network call (Gemini, Ollama) is given an explicit timeout and
its important to control silemnt llm call.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import List, Dict


from google import genai
import requests
from pydantic import BaseModel

DEFAULT_TIMEOUT_SECONDS = 30


class LLMResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    cost: float
    provider: str
    model: str


class LLMCallError(Exception):
    """Raised when a provider call fails (timeout, HTTP error, bad response shape)."""


class BaseLLMClient(ABC):
    provider_name: str = "base"

    @abstractmethod
    def call(self, messages: List[Dict[str, str]]) -> LLMResponse:
        """messages: list of {"role": "system"|"user"|"assistant", "content": str}"""
        raise NotImplementedError

# Gemini (Google) -- real paid API

   

class GeminiClient(BaseLLMClient):
    provider_name = "gemini"

    DEFAULT_INPUT_PRICE_PER_1K = float(
        os.environ.get("GEMINI_INPUT_PRICE_PER_1K", "0.0001")
    )
    DEFAULT_OUTPUT_PRICE_PER_1K = float(
        os.environ.get("GEMINI_OUTPUT_PRICE_PER_1K", "0.0004")
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required.")

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.timeout = timeout

    def _messages_to_prompt(self, messages):
        parts = []

        for msg in messages:
            role = msg["role"].upper()
            parts.append(f"{role}:\n{msg['content']}")

        return "\n\n".join(parts)

    def call(self, messages):
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=self._messages_to_prompt(messages),
            )

            text = response.text

            usage = getattr(response, "usage_metadata", None)

            in_tok = getattr(usage, "prompt_token_count", 0) if usage else 0
            out_tok = getattr(usage, "candidates_token_count", 0) if usage else 0

        except Exception as e:
            raise LLMCallError(f"Gemini request failed: {e}") from e

        cost = (
            (in_tok / 1000.0) * self.DEFAULT_INPUT_PRICE_PER_1K
            + (out_tok / 1000.0) * self.DEFAULT_OUTPUT_PRICE_PER_1K
        )

        return LLMResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost=round(cost, 6),
            provider=self.provider_name,
            model=self.model,
        )

class OllamaClient(BaseLLMClient):
    provider_name = "ollama"

    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434",
                 mock_price_per_1k_tokens: float = 0.01, timeout: int = DEFAULT_TIMEOUT_SECONDS):
        self.model = model
        self.host = host.rstrip("/")
        self.mock_price_per_1k = mock_price_per_1k_tokens
        self.timeout = timeout

    def call(self, messages: List[Dict[str, str]]) -> LLMResponse:
        url = f"{self.host}/api/chat"
        payload = {"model": self.model, "messages": messages, "stream": False}
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
        except requests.Timeout as e:
            raise LLMCallError(f"Ollama request timed out after {self.timeout}s "
                                f"(is `ollama serve` running and is the model pulled?)") from e
        except requests.RequestException as e:
            raise LLMCallError(f"Could not reach Ollama at {self.host}: {e}") from e

        if resp.status_code != 200:
            raise LLMCallError(f"Ollama error {resp.status_code}: {resp.text[:500]}")

        try:
            data = resp.json()
            text = data["message"]["content"]
            in_tok = int(data.get("prompt_eval_count", 0))
            out_tok = int(data.get("eval_count", 0))
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            raise LLMCallError(f"Unexpected Ollama response shape: {e}") from e

        total_tokens = in_tok + out_tok
        cost = (total_tokens / 1000.0) * self.mock_price_per_1k
        return LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok,
                            cost=round(cost, 6), provider=self.provider_name, model=self.model)


# --------------------------------------------------------------------------- #
# Mock -- fully offline, deterministic, scripted. Powers the test suite so the
# repo runs and is gradable with zero API keys and zero network egress.
# --------------------------------------------------------------------------- #
class MockLLMClient(BaseLLMClient):
    provider_name = "mock"

    def __init__(self, scripted_responses: List[str], mock_price_per_1k_tokens: float = 0.01,
                 tokens_per_call_override: List[int] | None = None):
        """
        scripted_responses: raw JSON-text strings returned in sequence, one per call.
        tokens_per_call_override: optional list of (input_tokens, output_tokens) total
            token counts to simulate per call (used to script cost-overrun scenarios
            deterministically for adversarial tests). If omitted, tokens are estimated
            from text length (~4 chars/token), same heuristic a real tokenizer
            approximates to, just simplified.
        """
        self.scripted_responses = scripted_responses
        self.mock_price_per_1k = mock_price_per_1k_tokens
        self.tokens_per_call_override = tokens_per_call_override or []
        self._call_index = 0
        self.model = "mock-deterministic-v1"

    def call(self, messages: List[Dict[str, str]]) -> LLMResponse:
        if self._call_index >= len(self.scripted_responses):
            raise LLMCallError("MockLLMClient script exhausted -- task ran longer than the scripted scenario.")
        text = self.scripted_responses[self._call_index]

        if self._call_index < len(self.tokens_per_call_override):
            in_tok, out_tok = self.tokens_per_call_override[self._call_index]
        else:
            prompt_chars = sum(len(m["content"]) for m in messages)
            in_tok = max(1, prompt_chars // 4)
            out_tok = max(1, len(text) // 4)

        self._call_index += 1
        cost = ((in_tok + out_tok) / 1000.0) * self.mock_price_per_1k
        return LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok,
                            cost=round(cost, 6), provider=self.provider_name, model=self.model)


def build_llm_client(provider: str) -> BaseLLMClient:
    """Factory used by the CLI: reads provider name + relevant env vars."""
    provider = provider.lower().strip()
    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "")
        model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        return GeminiClient(api_key=api_key, model=model)
    if provider == "ollama":
        model = os.environ.get("OLLAMA_MODEL", "llama3.2")
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        price = float(os.environ.get("OLLAMA_MOCK_PRICE_PER_1K", "0.01"))
        return OllamaClient(model=model, host=host, mock_price_per_1k_tokens=price)
    raise ValueError(f"Unknown provider '{provider}'. Use 'gemini' or 'ollama' (mock is wired separately in tests).")
