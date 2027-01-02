"""Use localgate with the official Anthropic Python SDK.

    pip install anthropic
    python examples/anthropic_sdk_example.py

The SDK adds /v1/messages to the base URL. Pass the system prompt separately
and send the conversation history with each follow-up question.
"""

import os

from anthropic import Anthropic

API_KEY = os.environ.get("LOCALGATE_API_KEY", "lg_your_key_here")
BASE_URL = os.environ.get("LOCALGATE_URL", "http://localhost:8000").rstrip("/").removesuffix("/v1")
MODEL = os.environ.get("LOCALGATE_MODEL", "llama3")

client = Anthropic(base_url=BASE_URL, api_key=API_KEY)


def two_turn_chat() -> None:
    system = "Answer each question in one short sentence."
    question = "What is a good name for a pet rabbit? Suggest just one name."
    first = client.messages.create(
        model=MODEL,
        max_tokens=128,
        system=system,
        messages=[{"role": "user", "content": question}],
    )
    print("Reply:", first.content[0].text)

    second = client.messages.create(
        model=MODEL,
        max_tokens=128,
        system=system,
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": first.content},
            {"role": "user", "content": "What name did you just suggest?"},
        ],
    )
    print("Follow-up:", second.content[0].text)


if __name__ == "__main__":
    two_turn_chat()
