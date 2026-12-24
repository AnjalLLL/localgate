"""Unit tests for memory.chunker."""

from localgate.memory.chunker import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []


def test_short_text_returns_single_chunk():
    text = "just a few words"
    assert chunk_text(text, chunk_size=100, overlap=10) == [text]


def test_long_text_splits_into_multiple_chunks():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1


def test_chunks_have_overlap():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    first_words = chunks[0].split()
    second_words = chunks[1].split()
    # last `overlap` words of chunk 1 should reappear at the start of chunk 2
    assert first_words[-20:] == second_words[:20]


def test_no_words_lost_across_chunks():
    words = [f"word{i}" for i in range(250)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=100, overlap=0)
    rejoined = " ".join(chunks).split()
    assert rejoined == words


def test_text_without_spaces_between_words_is_split():
    """Chinese, Japanese and Thai used to count as one word however long they were."""
    for text in (
        "本地模型网关保存对话记忆。" * 200,
        "ローカルモデルの記憶です。" * 200,
        "ภาษาไทย" * 200,
    ):
        chunks = chunk_text(text, chunk_size=100, overlap=0)
        assert len(chunks) > 1
        assert max(len(chunk) for chunk in chunks) <= 100
        assert "".join(chunks) == text


def test_long_unbroken_string_is_split():
    text = "".join(f"a{i}=f({i});" for i in range(1000))
    chunks = chunk_text(text, chunk_size=100, overlap=0)
    assert len(chunks) > 1
    assert max(len(chunk) for chunk in chunks) <= 100 * 8
    assert "".join(chunks) == text


def test_overlap_in_text_without_spaces():
    text = "".join(chr(0x4E00 + i) for i in range(250))
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert [len(chunk) for chunk in chunks] == [100, 100, 90]
    assert chunks[0][-20:] == chunks[1][:20]
    assert chunks[1][-20:] == chunks[2][:20]


def test_newlines_and_indentation_are_preserved():
    text = "\n".join(f"def f{i}():\n    return {i}\n" for i in range(100))
    chunks = chunk_text(text, chunk_size=40, overlap=0)
    assert len(chunks) > 1
    assert all(chunk in text for chunk in chunks)
    assert "def f0():\n    return 0\n\ndef f1():" in chunks[0]


def test_ordinary_long_words_still_count_as_one():
    """Existing chunk_size values keep their meaning for text that does use spaces."""
    text = " ".join(["internationalization", "Donaudampfschifffahrt"] * 50)
    assert chunk_text(text, chunk_size=100, overlap=10) == [text]


def test_whitespace_only_text_returns_no_chunks():
    assert chunk_text(" \n\t ") == []
