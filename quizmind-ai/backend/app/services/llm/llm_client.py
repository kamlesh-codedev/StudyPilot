from __future__ import annotations

import os
from typing import Any, Callable

from google import genai
from google.genai import types


LLMJsonCaller = Callable[[str, str], dict[str, Any] | str]


def create_gemini_json_caller(
    model_name: str | None = None,
    api_key: str | None = None,
) -> LLMJsonCaller:
    """Create the JSON-mode Gemini caller used by topic, quiz, and grading services."""
    resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) must be configured for AI workflows."
        )

    model = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=resolved_key)

    def call_json(system_prompt: str, user_prompt: str) -> str:
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
            ),
        )
        response_text = response.text
        if not response_text:
            raise RuntimeError(
                f"Gemini model {model!r} returned an empty response."
            )
        return response_text

    return call_json