"""Optional helper-model client used by the ``agent`` command (OpenAI-compatible chat API)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from .errors import ShikhiConfigError, ShikhiDependencyError, ShikhiRuntimeError
from .security import env_number

PROVIDERS: dict[str, dict[str, Any]] = {
    "pollinations": {"base_url": "https://text.pollinations.ai/openai", "model": "openai",
                     "api_key_env": None, "note": "no API key configured"},
    "groq": {"base_url": "https://api.groq.com/openai/v1/chat/completions",
             "model": "llama-3.3-70b-versatile", "api_key_env": "GROQ_API_KEY",
             "note": "requires GROQ_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "model": "gemini-2.0-flash", "api_key_env": "GEMINI_API_KEY",
               "note": "requires GEMINI_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1/chat/completions",
               "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY",
               "note": "requires OPENAI_API_KEY"},
}
MAX_ATTEMPTS = 3
RETRYABLE = {429, 500, 502, 503, 504}


def agent_chat(st: Any, system: str, user: str) -> str:
    """Send one chat request. HTTPS only, bounded response size, bounded retries."""
    url = st.agent["base_url"]
    if not str(url).lower().startswith("https://"):
        raise ShikhiConfigError("agent providers must use https:// URLs")
    key_env = st.agent["api_key_env"]
    key = os.environ.get(key_env) if key_env else None
    if key_env and not key:
        raise ShikhiDependencyError(f"this agent provider requires the {key_env} environment variable")
    timeout = env_number("SHIKHI_AGENT_TIMEOUT", 120, 1, 3600)
    limit = int(env_number("SHIKHI_MAX_AGENT_BYTES", 4_194_304, 1024, 1_073_741_824))
    body = json.dumps({"model": st.agent["model"], "temperature": 0.7, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": user}]}).encode("utf-8")
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    last: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (scheme checked above)
                raw = resp.read(limit + 1)
            if len(raw) > limit:
                raise ShikhiRuntimeError("agent provider response exceeded the size limit")
            content = json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty or invalid response content")
            return content
        except urllib.error.HTTPError as exc:
            detail = exc.read(300).decode("utf-8", "ignore")
            last = ShikhiRuntimeError(f"agent provider returned HTTP {exc.code}: {detail}")
            if exc.code not in RETRYABLE:
                raise last from exc
        except ShikhiRuntimeError:
            raise
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            last = ShikhiRuntimeError(f"agent provider failed: {exc}")
        if attempt < MAX_ATTEMPTS:
            time.sleep(min(2 ** attempt, 8))
    assert last is not None
    raise last
