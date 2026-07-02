"""
LLM client used by the orchestrator to turn (system prompt + candidates +
conversation history) into the final structured JSON reply.

Kept behind a thin interface (`generate_json`) so the backing model is a
one-line swap. Two backends are wired in:

- Anthropic (paid, best instruction-following for strict-JSON output)
- Groq (free tier, OpenAI-compatible API, fast enough for the 30s timeout --
  this is the practical default if you don't have API budget)

`get_llm_client()` picks whichever key is present in the environment,
preferring Anthropic if both are set. Add GEMINI/OpenRouter the same way if
needed later -- same `generate_json(system_prompt, messages) -> dict` shape.
"""
import json
import os

import requests

_ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
_GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(Exception):
    pass


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    return text.strip()


class AnthropicClient:
    def __init__(self):
        import anthropic  # imported lazily so the module is importable without the SDK installed

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate_json(self, system_prompt: str, messages: list[dict], max_tokens: int = 1024) -> dict:
        resp = self._client.messages.create(
            model=_ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=messages,
        )
        text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        text = _strip_code_fences(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"model did not return valid JSON: {e}\nraw: {text[:500]}") from e


class GroqClient:
    """
    Free-tier backend. Groq exposes an OpenAI-compatible chat completions API,
    so we hit it directly with `requests` rather than pulling in an extra SDK.
    `response_format: json_object` makes Llama 3.3 70B return valid JSON
    reliably, which matters since we have no server-side JSON repair beyond
    one retry.

    Sign up (no credit card) at https://console.groq.com, create a key, then:
        export GROQ_API_KEY=gsk_...
    """

    def __init__(self):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set")
        self._api_key = api_key

    def generate_json(self, system_prompt: str, messages: list[dict], max_tokens: int = 1024) -> dict:
        payload = {
            "model": _GROQ_MODEL,
            "max_tokens": max_tokens,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system_prompt}] + messages,
        }
        try:
            resp = requests.post(
                _GROQ_URL,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=25,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            raise LLMError(f"Groq request failed: {e}") from e

        data = resp.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected Groq response shape: {data}") from e

        text = _strip_code_fences(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"model did not return valid JSON: {e}\nraw: {text[:500]}") from e


class OfflineStubClient:
    """
    Deterministic, no-network fallback so the service is runnable and testable
    without an API key. NOT meant to pass the real evaluation -- it exists so
    `/health` and basic `/chat` smoke tests work in CI or a sandboxed reviewer
    environment without secrets configured.
    """

    def generate_json(self, system_prompt: str, messages: list[dict], max_tokens: int = 1024) -> dict:
        last_user = ""
        for m in reversed(messages):
            if m["role"] == "user":
                last_user = m["content"]
                break
        return {
            "reply": (
                "[offline-stub] No ANTHROPIC_API_KEY or GROQ_API_KEY configured, so this is a "
                f"canned response. You said: {last_user[:200]!r}. Set one of those env vars to "
                "enable real replies."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }


def get_llm_client():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicClient()
    if os.environ.get("GROQ_API_KEY"):
        return GroqClient()
    return OfflineStubClient()
