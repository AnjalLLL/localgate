# Coding agent

`localgate code` reads and edits files in a project using a model you already have.
For local use it talks directly to the configured inference backend: you do not need to
start the localgate gateway or create a gateway API key. See [Configuration](configuration.md)
for backend settings.

## 1. Start a session

For an Ollama example, start Ollama in one terminal and download a coding model:

```bash
ollama serve
```

In another terminal, with localgate installed and the model available:

```bash
ollama pull qwen2.5-coder:7b
localgate health
cd /path/to/your/project
localgate code -m qwen2.5-coder:7b --no-auto-approve
```

The last command starts an interactive session in the current directory. (When running
from a source checkout, use `uv run localgate` and pass `-C /path/to/your/project`.)
Try a read-only request first, such as "Find the test command and explain how this project
is organised." Type `/help` for the available session commands.

For a single task, supply it on the command line and the agent exits afterwards:

```bash
localgate code -C /path/to/your/project -m qwen2.5-coder:7b "Explain the failing parser test"
```

If you are logged in to a remote gateway, `--local` selects this machine's backend
instead; `--remote` selects the logged-in gateway. Remote mode changes where inference
runs, not where files are edited. See [Sharing](sharing.md) before connecting a device.

## 2. Choose a model

Specify a model with `-m` or `--model`, set `LOCALGATE_DEFAULT_MODEL`, or set a default
through `/config` in the interactive session. Without an explicit option the environment
and saved configuration supply defaults. In a session, `/model` opens a picker and
`/model <name>` switches directly to a model. Models with native tool calling usually
perform better, even though Ollama models without native tool calling can use the
grammar-constrained fallback.

Use a model available on your backend. A model that answers chat questions well may
still struggle to edit files or follow a sequence of tool calls. Compare results with
the benchmark below instead of choosing only by model size.

## 3. Teach the agent your project

Put standing instructions in a file at the root of your project. The agent reads
the first existing file from this list, in order:

1. `LOCALGATE.md`
2. `AGENTS.md`
3. `CLAUDE.md`

An existing `AGENTS.md` is enough: you do not need to duplicate it. Each turn also reads
optional user-wide instructions from `~/.config/localgate/LOCALGATE.md` (the user config
directory). Each file is limited to 8,000 characters.

For example, in a Python project where these commands really exist, a project
`LOCALGATE.md` might contain:

```markdown
# Project instructions

- Run tests with `pytest -q`.
- Keep source under src/ and tests under tests/.
- Add a regression test for bug fixes.
- Do not edit generated files or commit credentials.
```

Use `/init` to ask the agent to create or improve `LOCALGATE.md`. Review the contents
before relying on it; the instructions should describe the project's actual commands
and conventions, not invented ones.

## 4. Review changes as you work

The initial example uses manual mode. The agent presents file mutations as diffs; you
can accept or decline them. Select `--plan` to queue writes for review as a batch.
`--auto-approve` creates new files and runs common test, lint and read-only commands
without asking, while overwrites and deletes still require approval. Shift+Tab or `/mode` switches modes during an interactive session.

File tools are confined to the chosen project. Commands are offered only if a
supported sandbox is available; use `/tools` to see what's enabled, or `--no-commands`
to disable command execution completely. Review the working tree and test results
before committing. `/undo` and `/rewind [n]` restore file checkpoints.

Project conversation history and recalled context can be reused the next time you run
the agent there; use `--no-memory` to skip memory for a session. See the
[CLI reference](cli.md#localgate-code) for the full list of options and exit codes.

## 5. Benchmark a model before relying on it

Run the agent benchmark to compare models on small, throwaway programming projects:

```bash
localgate bench agent -m qwen2.5-coder:7b -m llama3.1:8b --json results.json
```

Make sure both models are installed or reachable first. The benchmark runs tool-driven
tasks and checks the results on disk in temporary directories; it does not edit your
real project. It reports pass/fail results, time and tool-call counts. The JSON output
is useful for comparing runs after a model or configuration change.

To focus on one task or category, add `--task`, for example `--task fix-bug`. For options
see the [benchmark CLI reference](cli.md#localgate-bench-agent). The benchmark does not
guarantee that a model will solve every task in your project. Use the results alongside
manual review and your own project's tests.
