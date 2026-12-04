"""llm_client.py -- Reliable chat-completion client with retry/backoff and live/mock mode switch."""
import os
import time
import warnings
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"

STATS = {
    "requests": 0,
    "rate_limits": 0,
    "retries": 0,
    "length_truncations": 0,
    "last_finish_reason": None,
}


class LLMError(RuntimeError):
    """Raised when the chat-completion API returns a non-retryable error or exhausts retries."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def reset_client_stats() -> None:
    """Reset the client call and rate-limit statistics counters."""
    STATS["requests"] = 0
    STATS["rate_limits"] = 0
    STATS["retries"] = 0
    STATS["length_truncations"] = 0
    STATS["last_finish_reason"] = None


def get_client_stats() -> dict:
    """Return a copy of the client call and rate-limit statistics."""
    return dict(STATS)


def _send_post(url: str, headers: dict, payload: dict):
    """Dispatch the HTTP POST request to mock_llm or a live endpoint based on LLM_MODE."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode == "live":
        return requests.post(url, headers=headers, json=payload, timeout=30)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
    *,
    url: str | None = None,
    headers: dict | None = None,
) -> str:
    """Call the chat-completion endpoint with exponential backoff on HTTP 429."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    target_url = url if url is not None else os.getenv("LLM_API_URL", mock_llm.URL)

    if headers is None:
        if mode == "live":
            api_key = os.getenv("OPENROUTER_API_KEY", "")
            if not api_key:
                raise LLMError("OPENROUTER_API_KEY environment variable is required when LLM_MODE=live.", status_code=401)
        else:
            api_key = os.getenv("OPENROUTER_API_KEY", "mock-local-key")
        req_headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    else:
        req_headers = dict(headers)

    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        STATS["requests"] += 1
        resp = _send_post(target_url, req_headers, payload)
        status = resp.status_code

        if status == 200:
            body = resp.json()
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason", "stop")
            STATS["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                STATS["length_truncations"] += 1
                warnings.warn("LLM response reached max_tokens (finish_reason='length').", RuntimeWarning)
            return choice["message"]["content"]

        if status == 429:
            STATS["rate_limits"] += 1
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                STATS["retries"] += 1
                time.sleep(delay)
                continue
            raise LLMError("Rate limit exceeded (HTTP 429) after maximum retries.", status_code=429)

        if status in (400, 401, 404):
            err_msg = resp.json().get("error", {}).get("message", resp.text)
            raise LLMError(f"Non-retryable API error HTTP {status}: {err_msg}", status_code=status)

        raise LLMError(f"Unexpected API status HTTP {status}: {resp.text}", status_code=status)

    raise LLMError("Failed to obtain completion after retries.")


def invoke_prompt_value(prompt_value, temperature: float = 0.0, max_tokens: int = 300) -> str:
    """Convert a LangChain PromptValue to chat messages and return the model reply text."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map.get(msg.type, msg.type), "content": msg.content}
        for msg in prompt_value.to_messages()
    ]
    return call_llm(messages, temperature=temperature, max_tokens=max_tokens)
