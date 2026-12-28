# Coding agent (`localgate code`)

`localgate code` is a built-in coding agent that runs against your local model through the gateway. It plans, runs tools, edits files and verifies its own work — and it asks before anything risky.

## Quick start

```bash
ollama pull qwen3:8b
localgate code              # opens the agent; type your task
localgate code --plan       # read-only planning mode
```

The agent walks the repo, follows your instructions and project context, and makes changes you can review. It needs a tool-calling model; see [Getting started](getting-started.md) for recommendations.

## How it works

1. **Explore** — reads the relevant files and project context.
2. **Plan** — states what it intends to change.
3. **Act** — edits files and runs commands through its tools.
4. **Verify** — runs the project's own checks and reports the result honestly.

## Sandbox and approvals

The agent runs in a sandbox with approval gates for risky actions. Use `--sandbox` to choose how much it may do without asking:

| Mode | Behaviour |
|---|---|
| `read-only` | Never modifies files or runs mutating commands. |
| `workspace-write` | May edit files inside the workspace; risky actions still ask. |
| `danger-full-access` | No sandbox restrictions. Use only in a disposable environment. |

Related flags: `--plan` (read-only planning), `--auto` (auto-approve safe actions), `--yolo` (skip approvals — use with care) and `--ask` (ask before every action).

## Main options

| Option | Description |
|---|---|
| `--model <id>` | Model to use (default: configured chat model). |
| `--cwd <path>` | Working directory for the agent. |
| `--plan` | Read-only planning mode. |
| `--sandbox <mode>` | `read-only`, `workspace-write` or `danger-full-access`. |
| `--auto` | Auto-approve safe actions. |
| `--yolo` | Skip approval prompts. |
| `--ask` | Ask before every action. |
| `--remote <url>` | Use a remote gateway instead of the local one. |
| `--max-steps <n>` | Maximum number of agent steps. |
| `--no-stream` | Disable streaming output. |
| `--help` | Show all options. |

Run `localgate code --help` for the full list; see also the [CLI reference](cli.md).

## Privacy and network behaviour

By default the agent talks to your local gateway and local model, so prompts and code stay on your machine. Two exceptions to be aware of:

- Web search/fetch tools send queries to DuckDuckGo and fetch the pages they return.
- `--remote <url>` sends requests to that remote gateway instead of your local one.

Avoid those tools/flags if you need a fully offline session.

## Tips

- Give the agent a concrete task and the command that verifies it (for example, the test suite).
- Start with `--plan` on unfamiliar codebases, then re-run without it to apply changes.
- Review the diff before committing — the agent can make mistakes, especially with small local models.
