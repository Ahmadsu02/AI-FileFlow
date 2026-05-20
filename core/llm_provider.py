"""
core/llm_provider.py - Unified LLM interface with automatic fallback.

Tries providers in order: Anthropic -> Groq -> Ollama (local).
Falls back silently to the next provider on failure.
The user does not see any switching - the experience is seamless.
"""

from abc import ABC, abstractmethod


# ============================================================
# Base class - every provider implements the same interface
# ============================================================
class LLMProvider(ABC):

    name: str = "BaseProvider"

    @abstractmethod
    def chat(self, system: str, messages: list, max_tokens: int) -> str:
        """Send messages and return the assistant's reply text."""
        pass


# ============================================================
# 1. Anthropic - Primary provider
# ============================================================
class AnthropicProvider(LLMProvider):

    name = "Anthropic"

    def __init__(self, api_key: str, model: str):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def chat(self, system, messages, max_tokens=2048):
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
        return response.content[0].text


# ============================================================
# 2. Groq - Fallback 1 (uses OpenAI-compatible API)
# ============================================================
class GroqProvider(LLMProvider):

    name = "Groq"

    def __init__(self, api_key: str, model: str):
        from openai import OpenAI
        # Groq is OpenAI-compatible; only the base URL differs
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = model

    def chat(self, system, messages, max_tokens=2048):
        # OpenAI/Groq format: system goes inside messages list
        full_messages = [{"role": "system", "content": system}] + messages

        response = self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},  # force valid JSON
        )
        return response.choices[0].message.content


# ============================================================
# 3. Ollama - Fallback 2 (fully local, no API key)
# ============================================================
class OllamaProvider(LLMProvider):

    name = "Ollama"

    def __init__(self, host: str, model: str):
        import requests
        self.requests = requests
        self.host = host.rstrip("/")
        self.model = model

    def chat(self, system, messages, max_tokens=2048):
        full_messages = [{"role": "system", "content": system}] + messages

        response = self.requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": full_messages,
                "stream": False,
                "format": "json",   # force JSON output
                "options": {
                    "num_predict": max_tokens,
                    "temperature": 0.3,
                },
            },
            timeout=60,
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama returned {response.status_code}: {response.text}"
            )

        data = response.json()
        return data["message"]["content"]


# ============================================================
# Multi-provider with silent fallback
# ============================================================
class MultiProvider:
    """
    Tries each provider in order. If one fails, moves to the next
    transparently - the caller only sees the final successful result
    or a single combined error if everyone fails.
    """

    def __init__(self, providers: list):
        if not providers:
            raise ValueError("At least one provider must be configured.")
        self.providers = providers
        self.last_used = None  # name of provider that handled the last call

    def chat(self, system: str, messages: list, max_tokens: int = 2048) -> str:
        errors = []

        for provider in self.providers:
            try:
                result = provider.chat(system, messages, max_tokens)
                self.last_used = provider.name
                return result
            except Exception as e:
                # Record the failure but stay silent to the user
                errors.append(f"{provider.name}: {type(e).__name__}: {e}")
                continue

        # All providers failed - raise a combined error
        raise RuntimeError(
            "All LLM providers failed.\n  - " + "\n  - ".join(errors)
        )


# ============================================================
# Factory: build the chain from config
# ============================================================
def build_llm() -> MultiProvider:
    """
    Build the provider chain based on what is configured in config.py.
    Order: Anthropic -> Groq -> Ollama
    """
    from config import (
        ANTHROPIC_API_KEY, CLAUDE_MODEL,
        GROQ_API_KEY, GROQ_MODEL,
        OLLAMA_HOST, OLLAMA_MODEL,
    )

    providers = []

    if ANTHROPIC_API_KEY:
        providers.append(AnthropicProvider(ANTHROPIC_API_KEY, CLAUDE_MODEL))

    if GROQ_API_KEY:
        providers.append(GroqProvider(GROQ_API_KEY, GROQ_MODEL))

    # Ollama is always added as the final local fallback
    providers.append(OllamaProvider(OLLAMA_HOST, OLLAMA_MODEL))

    return MultiProvider(providers)


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    print("[*] Building provider chain...")
    llm = build_llm()
    print(f"[+] Configured {len(llm.providers)} providers:")
    for p in llm.providers:
        print(f"    - {p.name} ({p.model})")

    print("\n[*] Testing chat...")
    try:
        reply = llm.chat(
            system="You are a helpful assistant. Always reply in JSON.",
            messages=[{"role": "user", "content": 'Reply with: {"status": "ok"}'}],
            max_tokens=100,
        )
        print(f"[+] Provider used: {llm.last_used}")
        print(f"[+] Reply: {reply}")
    except RuntimeError as e:
        print(f"[!] All providers failed:\n{e}")