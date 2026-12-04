
"""Reliable client for the offline mock LLM and optional live OpenRouter API."""

import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages to the configured LLM and return the assistant text."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    headers = {
        "Authorization": "Bearer mock-token",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if mode == "mock":
        url = mock_llm.URL
        post_function = mock_llm.post

    elif mode == "live":
        import requests

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        headers["Authorization"] = f"Bearer {api_key}"
        url = mock_llm.URL
        post_function = requests.post

    else:
        raise ValueError("LLM_MODE must be either 'mock' or 'live'.")

    for retry_number in range(4):
        if retry_number > 0:
            time.sleep(BASE_DELAY * (2 ** (retry_number - 1)))

        try:
            response = post_function(
                url,
                headers=headers,
                json=payload,
                timeout=30,
            )
        except Exception as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        if response.status_code == 429:
            if retry_number < 3:
                continue

            raise RuntimeError(
                "LLM request failed after 3 retries: HTTP 429 rate limit."
            )

        if response.status_code != 200:
            try:
                error_details = response.json().get("error", {})
            except (ValueError, AttributeError):
                error_details = response.text

            raise RuntimeError(
                f"LLM API error {response.status_code}: {error_details}"
            )

        try:
            result = response.json()
            choice = result["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "LLM returned an invalid response format."
            ) from exc

        if finish_reason == "length":
            warnings.warn(
                "LLM response was truncated because max_tokens was reached.",
                RuntimeWarning,
            )

        return content

    raise RuntimeError("LLM request failed unexpectedly.")
