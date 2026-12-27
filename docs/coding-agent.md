# Coding agent (`localgate code`)

`localgate code` is a built-in coding agent that runs against your local model through the gateway. It plans, runs tools, edits files and verifies its own work — and it asks before anything risky.

![localgate code in action](assets/code.svg)

## Quick start

```bash
ollama pull qwen3:8b
localgate code          # opens the agent; type your task
localgate code --continue   # resume the last session in this repo
```

The agent walks the repo, follows your instructions and project context, and makes changes you can review. It needs a tool-calling model; see [Model guide](model-guide.md) for recommendations.

## How it works

- **Plan → tools → verify.** It plans, runs tools, edits files, then checks its own work before calling a task done.
- **Approvals.** The first time a tool wants to write a file, run a command or reach the network, it asks; you can allow once or for the rest of the session. Reads and searches run without asking.
- **Verification loop.** After a change, it re-runs your tests and lint and fixes what broke.
- **Sessions.** Each run is saved under `.localgate/sessions/`, so `--continue` can pick up where you left off.

## Commands

| Command | What it does |
|---------|--------------|
| `localgate code` | Start the agent in the current repo |
| `localgate code --continue` | Resume the last session in this repo |

More flags are listed by `localgate code --help`.

## Safety model

- **Nothing leaves your machine.** All inference goes through your local gateway to Ollama; the agent adds no cloud calls of its own.
- **Risky actions need approval.** Writes, commands and network access prompt first (once or for the session); reads and searches do not.
- **Review the diff.** The agent verifies with your tests/lint, but treat its changes like any other contributor's and review before committing.

## Next steps

- [Model guide](model-guide.md) — pick a tool-calling model
- [Quickstart](quickstart.md) — get the gateway running first
- [CLI](cli.md) — the rest of the `localgate` commands
