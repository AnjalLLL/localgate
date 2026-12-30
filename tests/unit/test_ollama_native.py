"""Ollama's native /api/chat path: used when a request carries `options`/`format`
(so `num_ctx` actually reaches the model), translated to and from the OpenAI shape."""

import json
import time

import httpx
import pytest

from localgate.backends.ollama import OllamaBackend, from_native_response, to_native_request
from localgate.backends.openai_compat import OpenAICompatBackend
from localgate.core.errors import InvalidRequestError


def test_to_native_request_passes_one_image_as_base64():
    request = {
        "model": "qwen",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                    },
                ],
            }
        ],
    }
    message = to_native_request(request, stream=False)["messages"][0]
    assert message["content"] == "What is in this picture?"
    assert message["images"] == ["iVBORw0KGgo="]


def test_to_native_request_passes_several_images_in_order():
    request = {
        "model": "qwen",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
                    {"type": "text", "text": "Compare these."},
                    {"type": "image_url", "image_url": "data:image/jpeg;base64,BBBB"},
                ],
            }
        ],
    }
    message = to_native_request(request, stream=False)["messages"][0]
    assert message["content"] == "Compare these."
    assert message["images"] == ["AAAA", "BBBB"]


def test_to_native_request_text_only_has_no_images():
    request = {
        "model": "qwen",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
    }
    message = to_native_request(request, stream=False)["messages"][0]
    assert message["content"] == "Hello"
    assert "images" not in message


@pytest.mark.parametrize(
    "url",
    ["https://example.com/cat.png", "http://example.com/cat.png", "file:///tmp/cat.png", ""],
)
def test_to_native_request_refuses_images_it_cannot_pass_on(url):
    request = {
        "model": "qwen",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
        ],
    }
    with pytest.raises(InvalidRequestError) as excinfo:
        to_native_request(request, stream=False)
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "invalid_image_url"
    assert "data:" in excinfo.value.message


def test_to_native_request_converts_tool_history_and_options():
    request = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x = 1"},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "max_tokens": 512,
        "temperature": 0.2,
        "options": {"num_ctx": 16384},
    }
    body = to_native_request(request, stream=False)
    assert body["options"] == {"num_ctx": 16384, "num_predict": 512, "temperature": 0.2}
    assert body["messages"][1]["content"] == ""
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
    assert body["messages"][2]["tool_name"] == "read_file"
    assert body["tools"] == request["tools"]
    assert body["stream"] is False


@pytest.mark.parametrize(
    ("tool_choice", "expect_tools"),
    [(None, True), ("auto", True), ("none", False)],
)
def test_to_native_request_respects_tool_choice_none(tool_choice, expect_tools):
    request = {
        "model": "qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "options": {"num_ctx": 8192},
    }
    if tool_choice is not None:
        request["tool_choice"] = tool_choice

    body = to_native_request(request, stream=False)

    assert ("tools" in body) is expect_tools
    if expect_tools:
        assert body["tools"] == request["tools"]


def test_to_native_request_fills_tool_name_from_matching_call_id():
    request = {
        "model": "qwen",
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "get_time", "arguments": '{"tz": "UTC"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": "12:00"},
            {"role": "tool", "tool_call_id": "call_1", "content": "18 degrees"},
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "explicit_name",
                "content": "override",
            },
            {"role": "tool", "tool_call_id": "call_unknown", "content": "mystery"},
        ],
    }
    body = to_native_request(request, stream=False)
    assert body["messages"][1]["tool_name"] == "get_time"
    assert body["messages"][2]["tool_name"] == "get_weather"
    assert body["messages"][3]["tool_name"] == "explicit_name"
    assert body["messages"][4]["content"] == "mystery"
    assert "tool_name" not in body["messages"][4]


@pytest.mark.parametrize(
    ("sent", "options"),
    [
        ({"max_completion_tokens": 50}, {"num_predict": 50}),
        # A key's reply limit fills in max_tokens; the client's smaller number has to hold.
        ({"max_tokens": 100, "max_completion_tokens": 50}, {"num_predict": 50}),
        ({"frequency_penalty": 0.5}, {"frequency_penalty": 0.5}),
        ({"presence_penalty": -0.5}, {"presence_penalty": -0.5}),
        ({"max_completion_tokens": 50, "options": {"num_predict": 7}}, {"num_predict": 7}),
        (
            {
                "frequency_penalty": 0.5,
                "presence_penalty": 0.5,
                "options": {"frequency_penalty": 1.0, "presence_penalty": 0},
            },
            {"frequency_penalty": 1.0, "presence_penalty": 0},
        ),
    ],
)
def test_to_native_request_translates_openai_options(sent, options):
    assert to_native_request({"model": "m", **sent}, stream=False)["options"] == options


_SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}}


@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        ({"response_format": {"type": "json_object"}}, "json"),
        (
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "place", "strict": True, "schema": _SCHEMA},
                }
            },
            _SCHEMA,
        ),
        ({"response_format": {"type": "json_object"}, "format": _SCHEMA}, _SCHEMA),
        ({"response_format": {"type": "text"}}, None),
        ({"response_format": {"type": "json_schema"}}, None),
        ({"response_format": {"type": "json_schema", "json_schema": "place"}}, None),
        ({}, None),
    ],
)
def test_to_native_request_translates_response_format(sent, expected):
    body = to_native_request({"model": "m", **sent}, stream=False)
    assert body.get("format") == expected
    assert ("format" in body) == (expected is not None)


def test_from_native_response_produces_openai_tool_calls_and_usage():
    body = {
        "model": "qwen",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
        },
        "done": True,
        "prompt_eval_count": 10,
        "eval_count": 3,
    }
    before = int(time.time())
    out = from_native_response(body)
    assert before <= out["created"] <= int(time.time())
    assert type(out["created"]) is int
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["id"].startswith("call_")
    assert json.loads(call["function"]["arguments"]) == {"path": "a.py"}
    assert out["usage"] == {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}


async def test_chat_with_options_uses_native_route_and_without_uses_v1():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/api/chat":
            sent = json.loads(request.content)
            assert sent["options"]["num_ctx"] == 8192
            return httpx.Response(200, json={"message": {"content": "native"}, "done": True})
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "compat"}}]}
        )

    backend = OllamaBackend("http://ollama")
    backend._client = httpx.AsyncClient(
        base_url="http://ollama", transport=httpx.MockTransport(handler)
    )
    native = await backend.chat({"model": "m", "messages": [], "options": {"num_ctx": 8192}})
    compat = await backend.chat({"model": "m", "messages": []})
    assert native["choices"][0]["message"]["content"] == "native"
    assert compat["choices"][0]["message"]["content"] == "compat"
    assert seen == ["/api/chat", "/v1/chat/completions"]


async def test_native_stream_yields_openai_deltas_with_indexed_tool_calls():
    frames = [
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        {
            "message": {
                "content": "",
                "tool_calls": [{"function": {"name": "git_status", "arguments": {}}}],
            },
            "done": False,
        },
        {"message": {"content": ""}, "done": True, "prompt_eval_count": 5, "eval_count": 2},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="\n".join(json.dumps(f) for f in frames))

    backend = OllamaBackend("http://ollama")
    backend._client = httpx.AsyncClient(
        base_url="http://ollama", transport=httpx.MockTransport(handler)
    )
    request = {"model": "m", "messages": [], "options": {"num_ctx": 1}}
    before = int(time.time())
    chunks = [c async for c in backend.chat_stream(request)]
    assert len(chunks) == len(frames)
    first = chunks[0]
    assert first["id"].startswith("chatcmpl-")
    assert before <= first["created"] <= int(time.time())
    assert type(first["created"]) is int
    for chunk in chunks:
        assert chunk["id"] == first["id"]
        assert chunk["created"] == first["created"]
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["model"] == request["model"]
    second = [c async for c in backend.chat_stream(request)]
    assert second[0]["id"] != first["id"]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "Hello"
    calls = [tc for c in chunks for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert calls[0]["index"] == 0 and calls[0]["function"]["name"] == "git_status"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"]["total_tokens"] == 7


async def test_generic_backend_strips_native_only_keys():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    backend = OpenAICompatBackend("http://vllm")
    backend._client = httpx.AsyncClient(
        base_url="http://vllm", transport=httpx.MockTransport(handler)
    )
    await backend.chat(
        {"model": "m", "messages": [], "options": {"num_ctx": 1}, "format": {}, "keep_alive": "5m"}
    )
    assert "options" not in captured and "format" not in captured and "keep_alive" not in captured


@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "minimal"}, "low"),
        ({"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "medium"}, "medium"),
        ({"reasoning_effort": "high"}, "high"),
        ({"reasoning_effort": "xhigh"}, "max"),
        ({"reasoning_effort": "ultra"}, "max"),
        ({"reasoning_effort": "max"}, "max"),
        ({"think": False, "reasoning_effort": "high"}, False),
        ({"think": True, "reasoning_effort": "none"}, True),
        ({"think": "low"}, "low"),
        ({"think": "xhigh", "reasoning_effort": "minimal"}, "xhigh"),
    ],
)
def test_native_think_option_preserves_explicit_client_selection(sent, expected):
    body = to_native_request({"model": "m", "options": {"num_ctx": 8192}, **sent}, stream=False)
    assert body["think"] == expected
    assert body["options"] == {"num_ctx": 8192}


def test_native_think_option_omitted_when_not_requested():
    body = to_native_request({"model": "m", "options": {"num_ctx": 8192}}, stream=False)
    assert "think" not in body


def test_native_response_preserves_provider_metadata_separately_from_content():
    response = from_native_response(
        {"message": {"content": "answer", "thinking": "synthetic metadata"}, "done": True}
    )
    message = response["choices"][0]["message"]
    assert message["content"] == "answer"
    assert message["reasoning"] == "synthetic metadata"
    plain = from_native_response({"message": {"content": "answer"}, "done": True})
    assert "reasoning" not in plain["choices"][0]["message"]


async def test_native_stream_preserves_provider_metadata_chunks():
    frames = [
        {"message": {"content": "", "thinking": "synthetic "}, "done": False},
        {"message": {"content": "answer", "thinking": "metadata"}, "done": False},
        {"message": {"content": ""}, "done": True, "prompt_eval_count": 3, "eval_count": 4},
    ]

    def handler(request):
        return httpx.Response(200, text="\n".join(json.dumps(frame) for frame in frames))

    backend = OllamaBackend("http://ollama")
    backend._client = httpx.AsyncClient(
        base_url="http://ollama", transport=httpx.MockTransport(handler)
    )
    try:
        chunks = [
            chunk
            async for chunk in backend.chat_stream(
                {"model": "m", "messages": [], "options": {"num_ctx": 8192}}
            )
        ]
    finally:
        await backend._client.aclose()
    deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
    assert "".join(delta.get("reasoning", "") for delta in deltas) == "synthetic metadata"
    assert "".join(delta.get("content", "") for delta in deltas) == "answer"
    assert "reasoning" not in deltas[-1]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["total_tokens"] == 7


async def test_explicit_native_think_false_selects_native_route():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"message": {"content": "answer"}, "done": True})

    backend = OllamaBackend("http://ollama")
    backend._client = httpx.AsyncClient(
        base_url="http://ollama", transport=httpx.MockTransport(handler)
    )
    try:
        await backend.chat({"model": "m", "messages": [], "think": False})
    finally:
        await backend._client.aclose()
    assert seen[0][0] == "/api/chat"
    assert seen[0][1]["think"] is False


async def test_reasoning_effort_only_keeps_openai_compatible_route():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

    backend = OllamaBackend("http://ollama")
    backend._client = httpx.AsyncClient(
        base_url="http://ollama", transport=httpx.MockTransport(handler)
    )
    try:
        await backend.chat({"model": "m", "messages": [], "reasoning_effort": "low"})
    finally:
        await backend._client.aclose()
    assert seen[0][0] == "/v1/chat/completions"
    assert seen[0][1]["reasoning_effort"] == "low"
    assert "think" not in seen[0][1]


def _model_that_cannot_think(bodies: list[dict], error: str = '"m" does not support thinking'):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("think"):
            return httpx.Response(400, json={"error": error})
        return httpx.Response(200, json={"message": {"content": "hi"}, "done": True})

    backend = OllamaBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    )
    return backend


async def _reply(backend: OllamaBackend, request: dict, stream: bool) -> str:
    if not stream:
        return (await backend.chat(request))["choices"][0]["message"]["content"]
    chunks = [chunk async for chunk in backend.chat_stream(request)]
    return "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)


NATIVE_REQUEST = {
    "model": "m",
    "messages": [{"role": "user", "content": "hello"}],
    "options": {"num_ctx": 4096},
}


@pytest.mark.parametrize("stream", [False, True])
async def test_reasoning_effort_is_left_out_for_a_model_that_cannot_think(stream):
    bodies: list[dict] = []
    backend = _model_that_cannot_think(bodies)

    assert await _reply(backend, {**NATIVE_REQUEST, "reasoning_effort": "low"}, stream) == "hi"
    assert [body.get("think") for body in bodies] == ["low", None]
    assert bodies[1]["options"] == {"num_ctx": 4096}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"think": True, "reasoning_effort": "low"}, '"m" does not support thinking'),
        ({"reasoning_effort": "low"}, "invalid options"),
    ],
)
async def test_other_refusals_are_reported_and_not_sent_again(stream, fields, error):
    bodies: list[dict] = []
    backend = _model_that_cannot_think(bodies, error)

    with pytest.raises(httpx.HTTPStatusError):
        await _reply(backend, {**NATIVE_REQUEST, **fields}, stream)
    assert len(bodies) == 1
