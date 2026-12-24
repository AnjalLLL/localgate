"""Unit tests for core.token_counter."""

import pytest
import tiktoken

from localgate.core.errors import InvalidRequestError
from localgate.core.token_counter import count_message_tokens, count_tokens, decode_tokens


def test_count_tokens_empty_string():
    assert count_tokens("") == 0


def test_count_tokens_nonzero_for_text():
    assert count_tokens("hello world") > 0


def test_count_tokens_scales_with_length():
    short = count_tokens("hi")
    long = count_tokens("hi " * 50)
    assert long > short


def test_count_message_tokens_sums_all_messages():
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there"}]
    total = count_message_tokens(messages)
    assert total == count_tokens("hello") + count_tokens("hi there")


def test_count_message_tokens_handles_missing_content():
    messages = [{"role": "system"}]  # no "content" key
    assert count_message_tokens(messages) == 0


def test_text_that_spells_out_a_special_token_is_counted_as_text():
    assert count_tokens("before <|endoftext|> after") > count_tokens("before after")


@pytest.mark.parametrize("text", ["hello world", "Grüße, 世界 🦙", "a <|endoftext|> b", ""])
def test_decode_tokens_restores_the_text(text):
    tokens = tiktoken.get_encoding("cl100k_base").encode(text, disallowed_special=())
    assert decode_tokens(tokens) == text


# In a gap of the vocabulary, past its end, negative, and too big for the tokenizer.
@pytest.mark.parametrize("token", [100256, 100277, -1, 2**32, 10**30])
def test_decode_tokens_rejects_an_id_that_does_not_exist(token):
    with pytest.raises(InvalidRequestError, match="cl100k_base"):
        decode_tokens([15339, token])
