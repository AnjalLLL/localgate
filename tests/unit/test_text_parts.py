"""A text part whose value is null counts as empty text, not a crash (#197)."""

from localgate.backends.fake import _text
from localgate.backends.ollama import _text_content
from localgate.core.token_counter import count_message_tokens
from localgate.core.types import ChatMessage


def test_chat_message_null_text_part_is_empty_and_keeps_other_parts():
    msg = ChatMessage(
        role="user",
        content=[{"type": "text", "text": None}, {"type": "text", "text": "hello"}],
    )
    assert msg.text() == "hello"
    assert ChatMessage(role="user", content=[{"type": "text", "text": None}]).text() == ""


def test_token_counter_treats_null_text_part_as_empty():
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": None}, {"type": "text", "text": "hi"}],
        }
    ]
    assert count_message_tokens(messages) == count_message_tokens(
        [{"role": "user", "content": "hi"}]
    )


def test_backends_treat_null_text_part_as_empty():
    message = {
        "role": "user",
        "content": [{"type": "text", "text": None}, {"type": "text", "text": "hi"}],
    }
    missing = [{"type": "text"}, {"type": "text", "text": "hi"}]
    assert _text_content(message["content"]) == _text_content(missing)
    assert _text(message) == _text({"role": "user", "content": missing})
    assert _text_content([{"type": "text", "text": None}]) == ""
    assert _text({"role": "user", "content": [{"type": "text", "text": None}]}) == ""
