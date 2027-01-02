"""MCP client support: config load/save, and a real end-to-end connection to a
subprocess MCP server (`tests/fixtures/fake_mcp_server.py`) rather than a
mocked `ClientSession` — this is the actual protocol, not a stand-in for it.
"""

import asyncio
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localgate.agent.mcp import (
    McpRegistry,
    McpServerConfig,
    McpServerConnection,
    is_mcp_tool_name,
    load_mcp_servers,
    save_mcp_servers,
)

FAKE_SERVER = str(Path(__file__).parent.parent / "fixtures" / "fake_mcp_server.py")


def _config(name: str = "fake") -> McpServerConfig:
    return McpServerConfig(name=name, command=sys.executable, args=[FAKE_SERVER])


# ------------------------------------------------------------------- config file


def test_load_mcp_servers_missing_file_returns_empty(tmp_path):
    assert load_mcp_servers(tmp_path / "missing.json") == []


def test_save_then_load_round_trips(tmp_path):
    path = tmp_path / "mcp_servers.json"
    servers = [
        McpServerConfig(name="a", command="cmd-a", args=["--x"], env={"K": "V"}),
        McpServerConfig(name="b", command="cmd-b", args=[]),
    ]
    save_mcp_servers(servers, path)
    assert load_mcp_servers(path) == servers


def test_load_mcp_servers_ignores_malformed_entries(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text(
        '[{"name": "ok", "command": "x"}, {"missing": "fields"}, "not-a-dict"]',
        encoding="utf-8",
    )
    servers = load_mcp_servers(path)
    assert len(servers) == 1
    assert servers[0].name == "ok"


def test_load_mcp_servers_tolerates_invalid_json(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text("not json", encoding="utf-8")
    assert load_mcp_servers(path) == []


def test_load_mcp_servers_tolerates_a_non_list_top_level(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text('{"not": "a list"}', encoding="utf-8")
    assert load_mcp_servers(path) == []


def test_url_server_loads_with_headers_and_round_trips(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text(
        '[{"name": "shop", "url": "http://localhost:8000/mcp", '
        '"headers": {"Authorization": "Bearer abc"}}]',
        encoding="utf-8",
    )
    servers = load_mcp_servers(path)
    assert servers == [
        McpServerConfig(
            name="shop", url="http://localhost:8000/mcp", headers={"Authorization": "Bearer abc"}
        )
    ]

    out = tmp_path / "out.json"
    save_mcp_servers(servers, out)
    assert load_mcp_servers(out) == servers
    assert "top-secret-token" not in repr(servers[0]) and "Bearer abc" not in repr(servers[0])


def test_load_mcp_servers_skips_entries_with_both_or_neither(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text(
        '[{"name": "both", "command": "x", "url": "http://x/mcp"}, '
        '{"name": "neither"}, '
        '{"name": "badheaders", "url": "http://x/mcp", "headers": "not an object"}, '
        '{"name": "ok", "url": "http://x/mcp", "headers": {"A": 1, "B": "two"}}]',
        encoding="utf-8",
    )
    servers = load_mcp_servers(path)
    assert servers == [McpServerConfig(name="ok", url="http://x/mcp", headers={"B": "two"})]


def test_load_mcp_servers_skips_headers_httpx_would_print(tmp_path, monkeypatch):
    import json

    import localgate.agent.mcp as mcp_mod

    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        mcp_mod,
        "logger",
        SimpleNamespace(warning=lambda event, **kw: warnings.append((event, kw))),
    )
    entries = [
        {"name": "space", "url": "http://x/mcp", "headers": {"Authorization": "Bearer SECRET-1 "}},
        {
            "name": "newline",
            "url": "http://x/mcp",
            "headers": {"X-Api-Key": "Bearer SECRET-2" + chr(10)},
        },
        {"name": "tab", "url": "http://x/mcp", "headers": {"X-Key": "SECRET-3" + chr(9)}},
        {"name": "leading", "url": "http://x/mcp", "headers": {"X-Lead": " Bearer SECRET-4"}},
        {"name": "null", "url": "http://x/mcp", "headers": {"X-Null": "SECRET-5" + chr(0)}},
        {"name": "ok", "url": "http://x/mcp", "headers": {"Authorization": "Bearer good"}},
    ]
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    servers = load_mcp_servers(path)
    assert servers == [
        McpServerConfig(name="ok", url="http://x/mcp", headers={"Authorization": "Bearer good"})
    ]
    headers = [kw["header"] for _, kw in warnings]
    assert headers == ["Authorization", "X-Api-Key", "X-Key", "X-Lead", "X-Null"]
    assert all(event == "mcp_server_config_skipped" for event, _ in warnings)
    assert "SECRET" not in repr(warnings)


def test_http_timeout_allows_slow_tools_and_bounds_connect():
    import localgate.agent.mcp as mcp_mod

    assert mcp_mod._HTTP_TIMEOUT.read == 300.0
    assert mcp_mod._HTTP_TIMEOUT.connect == 5.0
    assert mcp_mod._START_TIMEOUT <= 15.0


def test_slow_http_start_is_cut_off(monkeypatch):
    import localgate.agent.mcp as mcp_mod

    monkeypatch.setattr(mcp_mod, "_START_TIMEOUT", 0.5)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    listener.settimeout(0.2)
    port = int(listener.getsockname()[1])
    held: list[socket.socket] = []
    stop = threading.Event()

    def accept_and_hold() -> None:
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except OSError:
                continue
            held.append(conn)

    thread = threading.Thread(target=accept_and_hold, daemon=True)
    thread.start()
    registry = McpRegistry()
    errors: list[tuple[str, Exception]] = []
    try:
        started = time.time()
        asyncio.run(
            registry.connect_all(
                [McpServerConfig(name="slow", url=f"http://127.0.0.1:{port}/mcp")],
                on_error=lambda name, exc: errors.append((name, exc)),
            )
        )
        assert [name for name, _ in errors] == ["slow"]
        assert isinstance(errors[0][1], TimeoutError)
        assert "slow" in str(errors[0][1])
        assert time.time() - started < 5
        assert registry.servers() == []
    finally:
        stop.set()
        listener.close()
        for conn in held:
            conn.close()
        thread.join(timeout=2)


async def test_registry_connect_all_stops_on_ctrl_c(monkeypatch):
    async def cancelled(self):
        raise asyncio.CancelledError()

    monkeypatch.setattr(McpServerConnection, "connect", cancelled)
    errors: list[tuple[str, Exception]] = []
    registry = McpRegistry()
    with pytest.raises(asyncio.CancelledError):
        await registry.connect_all(
            [_config()], on_error=lambda name, exc: errors.append((name, exc))
        )
    assert errors == []
    assert registry.servers() == []


# ------------------------------------------------------------ real HTTP server


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def http_mcp_server():
    import uvicorn
    from mcp.server.fastmcp import FastMCP

    fast = FastMCP("webfake")

    @fast.tool()
    def echo(text: str) -> str:
        """Echo the given text back over HTTP."""
        return f"http echo: {text}"

    seen_headers: list[dict[str, str]] = []
    app = fast.streamable_http_app()

    async def wrapped(scope, receive, send):
        if scope["type"] == "http":
            seen_headers.append(
                {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            )
        await app(scope, receive, send)

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(wrapped, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "local HTTP MCP server did not start"
    try:
        yield f"http://127.0.0.1:{port}/mcp", seen_headers
    finally:
        server.should_exit = True
        thread.join(timeout=5)


async def test_connect_streamable_http_server_sends_headers_and_calls_tools(http_mcp_server):
    url, seen_headers = http_mcp_server
    connection = McpServerConnection(
        McpServerConfig(name="web", url=url, headers={"Authorization": "Bearer s3cret"})
    )
    try:
        await connection.connect()
        assert {t["function"]["name"] for t in connection.tools} == {"mcp__web__echo"}
        assert await connection.call_tool("echo", {"text": "hi"}) == "http echo: hi"
        assert any(h.get("authorization") == "Bearer s3cret" for h in seen_headers)
    finally:
        await connection.aclose()


async def test_unreachable_http_server_is_skipped_and_header_stays_secret():
    port = _free_port()
    config = McpServerConfig(
        name="down",
        url=f"http://127.0.0.1:{port}/mcp",
        headers={"Authorization": "Bearer top-secret-token"},
    )
    assert "top-secret-token" not in repr(config)
    errors: list[tuple[str, Exception]] = []
    registry = McpRegistry()
    started = time.time()
    try:
        await registry.connect_all([config], on_error=lambda n, e: errors.append((n, e)))
        assert [name for name, _ in errors] == ["down"]
        assert "top-secret-token" not in str(errors[0][1])
        assert registry.servers() == []
        assert time.time() - started < 8
    finally:
        await registry.aclose()


async def test_connection_rejects_both_or_neither_command_and_url():
    for config in (
        McpServerConfig(name="both", command="x", url="http://x/mcp"),
        McpServerConfig(name="neither"),
    ):
        with pytest.raises(ValueError, match="exactly one of command or url"):
            await McpServerConnection(config).connect()


# --------------------------------------------------------------- tool name helpers


def test_is_mcp_tool_name():
    assert is_mcp_tool_name("mcp__fake__echo") is True
    assert is_mcp_tool_name("read_file") is False
    assert is_mcp_tool_name("web_search") is False


# ---------------------------------------------------------- real subprocess server


async def test_connect_lists_qualified_tool_schemas():
    connection = McpServerConnection(_config())
    try:
        await connection.connect()
        names = {t["function"]["name"] for t in connection.tools}
        assert names == {"mcp__fake__echo", "mcp__fake__fail"}
        echo_schema = next(
            t for t in connection.tools if t["function"]["name"] == "mcp__fake__echo"
        )
        assert echo_schema["type"] == "function"
        assert "text" in echo_schema["function"]["parameters"]["properties"]
    finally:
        await connection.aclose()


async def test_call_tool_returns_text_result():
    connection = McpServerConnection(_config())
    try:
        await connection.connect()
        result = await connection.call_tool("echo", {"text": "hello"})
        assert result == "echo: hello"
    finally:
        await connection.aclose()


async def test_call_tool_reports_a_server_side_error():
    connection = McpServerConnection(_config())
    try:
        await connection.connect()
        result = await connection.call_tool("fail", {})
        assert "Error from MCP tool" in result
        assert "intentional failure" in result
    finally:
        await connection.aclose()


async def test_call_tool_before_connect_says_so():
    connection = McpServerConnection(_config())
    result = await connection.call_tool("echo", {"text": "x"})
    assert "not connected" in result


# ------------------------------------------------------------------------ registry


async def test_registry_connects_and_aggregates_tools():
    registry = McpRegistry()
    try:
        await registry.connect_all([_config("fake")])
        names = {t["function"]["name"] for t in registry.tool_schemas}
        assert names == {"mcp__fake__echo", "mcp__fake__fail"}
    finally:
        await registry.aclose()


async def test_registry_call_tool_routes_to_the_right_server():
    registry = McpRegistry()
    try:
        await registry.connect_all([_config("fake")])
        result = await registry.call_tool("mcp__fake__echo", {"text": "routed"})
        assert result == "echo: routed"
    finally:
        await registry.aclose()


async def test_registry_call_tool_unknown_server():
    registry = McpRegistry()
    result = await registry.call_tool("mcp__nope__echo", {})
    assert "Unknown MCP server" in result


async def test_registry_call_tool_malformed_name():
    registry = McpRegistry()
    result = await registry.call_tool("not_a_qualified_name", {})
    assert "Unknown tool" in result


async def test_registry_connect_all_is_best_effort_on_a_bad_server():
    registry = McpRegistry()
    errors: list[tuple[str, Exception]] = []
    bad_config = McpServerConfig(name="broken", command="/no/such/binary", args=[])
    try:
        await registry.connect_all(
            [bad_config, _config("fake")], on_error=lambda name, exc: errors.append((name, exc))
        )
        assert [name for name, _ in errors] == ["broken"]
        # the good server still connected despite the bad one failing
        names = {t["function"]["name"] for t in registry.tool_schemas}
        assert "mcp__fake__echo" in names
    finally:
        await registry.aclose()


async def test_registry_servers_lists_names_and_tools():
    registry = McpRegistry()
    try:
        await registry.connect_all([_config("fake")])
        servers = registry.servers()
        assert len(servers) == 1
        name, tool_names = servers[0]
        assert name == "fake"
        assert set(tool_names) == {"mcp__fake__echo", "mcp__fake__fail"}
    finally:
        await registry.aclose()
