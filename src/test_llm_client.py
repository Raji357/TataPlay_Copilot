
"""Tests for the reliable LLM client."""

import warnings

import mock_llm
from src.llm_client import call_llm


def test_basic_response():
    """Test a normal mock LLM response."""
    mock_llm.reset()

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is my name?"},
    ]

    answer = call_llm(messages)

    assert answer == "I do not know your name."
    print("PASS: Basic response")


def test_authentication_and_url_errors():
    """Test missing authorization and incorrect URL errors."""
    mock_llm.reset()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
    }

    response = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json=payload,
    )
    assert response.status_code == 401

    response = mock_llm.post(
        "https://wrong-url.com",
        headers={"Authorization": "Bearer test-token"},
        json=payload,
    )
    assert response.status_code == 404

    print("PASS: Authentication 401 and wrong URL 404")


def test_token_limit():
    """Test that a short token limit produces finish_reason length."""
    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Authorization": "Bearer test-token",
            "Content-Type": "application/json",
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {"role": "user", "content": "What is my name?"}
            ],
            "max_tokens": 3,
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "length"

    print("PASS: Token limit produces finish_reason=length")


def test_conversation_memory():
    """Test that the mock uses only the messages in the current request."""
    mock_llm.reset()

    first_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is my name?"},
    ]

    answer = call_llm(first_messages)
    assert answer == "I do not know your name."

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ]

    answer = call_llm(conversation)
    assert answer == "Your name is Asha."

    print("PASS: Conversation context and stateless behavior")


def test_rate_limit_retries():
    """Test recovery from rate limits across 30 successful requests."""
    mock_llm.reset()

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
    ]

    for _ in range(30):
        answer = call_llm(messages)
        assert answer == (
            "I am a mock assistant. I can classify tickets, "
            "extract ticket fields, answer policy questions "
            "and write retention briefs."
        )

    total_calls = mock_llm._state["calls"]

    assert total_calls == 33

    print("PASS: 30 requests recovered from 3 rate limits")
    print("Total mock post calls:", total_calls)


def main():
    """Run all client tests."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        test_basic_response()
        test_authentication_and_url_errors()
        test_token_limit()
        test_conversation_memory()
        test_rate_limit_retries()

    print("\nAll LLM client tests passed!")


if __name__ == "__main__":
    main()
