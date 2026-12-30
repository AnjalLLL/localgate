# CLI reference

Every `localgate` command, with its main options and an example. `localgate <command> --help`
prints the same options in the terminal, and `localgate --version` prints the installed version.

Most commands read the same settings as the server: `LOCALGATE_*` environment variables, then
`.env` in the current directory, then the per-user file `~/.config/localgate/localgate.env`.
[Configuration](configuration.md) lists them all.

The commands work on the database and the inference backend directly, so the gateway doesn't
have to be running. `login`, `whoami` and `code --remote` are the ones that talk to a gateway.

| Task | Commands |
|---|---|
| Set up and run | [`init`](#localgate-init), [`serve`](#localgate-serve), [`service`](#localgate-service), [`deploy`](#localgate-deploy) |
| Check | [`health`](#localgate-health), [`doctor`](#localgate-doctor), [`backends`](#localgate-backends), [`version`](#localgate-version) |
| Manage access | [`keys`](#localgate-keys), [`users`](#localgate-users), [`admin-key`](#localgate-admin-key), [`audit`](#localgate-audit) |
| Database | [`db`](#localgate-db) |
| Use another gateway | [`discover`](#localgate-discover), [`login`](#localgate-login), [`whoami`](#localgate-whoami), [`logout`](#localgate-logout) |
| Coding agent and voice | [`code`](#localgate-code), [`bench`](#localgate-bench), [`voice`](#localgate-voice) |

## `localgate init`

First-time setup: creates the config and data directories, generates an admin key and runs the
database migrations. Safe to run again, because it skips what is already done. It's optional:
the first `localgate serve` does the same.

| Option | Description |
|---|---|
| `--force` | Generate a new admin key even if one exists. |
| `--dry-run` | Print the paths it would use. Writes no key and runs no migrations. |

```bash
localgate init
```

## `localgate serve`

Starts the gateway and shares it with the other devices on your network. The first start creates
an admin key and, in a terminal, asks for the email and password of your dashboard login.

If you set an address yourself, with `--host` or `LOCALGATE_HOST`, that one is used instead of
sharing by default.

| Option | Default | Description |
|---|---|---|
| `--share` / `--local` | share | Share on the network, or keep the gateway to this machine. |
| `--public` | off | Also open an internet address through a free Cloudflare tunnel. It changes at every start. |
| `--host` | `LOCALGATE_HOST` | Interface to bind. |
| `--port` | `LOCALGATE_PORT` (`8000`) | Port to bind. |
| `--workers` | `1` | Worker processes. Each has its own prompt cache, and its own rate limits unless `LOCALGATE_REDIS_URL` is set. |
| `--reload` | off | For development: restart when a Python file in or below the current directory changes. Runs one process, whatever `--workers` says. On Windows, a restart also closes the `--public` address. |
| `--proxy-headers` / `--no-proxy-headers` | off | Trust `X-Forwarded-For` and `X-Forwarded-Proto` from a reverse proxy. |
| `--forwarded-allow-ips` | `FORWARDED_ALLOW_IPS` | The proxy addresses to trust, comma-separated, or `*`. Needs `--proxy-headers`. |

```bash
localgate serve --local --port 9000
```

See [Sharing your GPU](sharing.md) and [Deployment](deployment.md).

## `localgate service`

Runs `localgate serve` in the background as a per-user service: launchd on macOS, a systemd user
unit on Linux, Task Scheduler on Windows.

### `localgate service install`

Starts the gateway now and at every login. If it crashes, macOS and Linux start it again; Windows
does so at the next login.

| Option | Description |
|---|---|
| `--share` / `--local` | As for [`serve`](#localgate-serve). |
| `--public` | As for `serve`. |
| `--host`, `--port` | As for `serve`. |
| `--dry-run` | Show what would be installed, without installing it. |

```bash
localgate service install --public
```

### `localgate service status`

Shows whether the service is installed and running. Exits with 1 if it isn't installed, and on
Linux also if it isn't running.

```bash
localgate service status
```

### `localgate service logs`

Prints the service's recent log output.

```bash
localgate service logs
```

### `localgate service uninstall`

Stops the service and removes it from login.

```bash
localgate service uninstall
```

## `localgate deploy`

Writes the files for running localgate on a server with automatic HTTPS: a `Caddyfile`, a
`localgate.env` with a new admin key, and a `docker-compose.yml` or a systemd unit. It only
writes files, and prints the next steps.

| Option | Default | Description |
|---|---|---|
| `--domain` | *(required)* | Public domain name. |
| `--target` | `compose` | `compose` (Docker Compose with Caddy) or `systemd` (a unit, with Caddy on the host). |
| `--expose-admin` | off | Add a block for `/admin`, `/dashboard`, `/metrics` and the API docs to the `Caddyfile`. It answers 403 until you fill in the addresses to allow. Without it only `/v1` and `/health` are reachable. |
| `--output-dir`, `-o` | `.` | Where to write the files. |

```bash
localgate deploy --domain gw.example.com --target compose -o deploy/
```

## `localgate health`

Checks that the configured inference backend(s) and the database can be reached, and counts
each reachable backend's models. When `LOCALGATE_BACKENDS` is set, each entry is checked and
printed on its own line with its name and address instead of `LOCALGATE_BACKEND_URL`. Exits
with 1 if any backend or the database check fails.

```bash
localgate health
```

## `localgate doctor`

Shows how this installation is set up: config and data paths, file permissions, which database
URL is used and where it comes from, who can reach the gateway, and whether the database is
migrated. Exits with 1 if the env file is missing, a setting is invalid or the database can't be
opened. It doesn't contact the inference backend; use [`health`](#localgate-health) for that.

```bash
localgate doctor
```

## `localgate backends`

Lists the installed backends, plugins included. These are the values `LOCALGATE_BACKEND_TYPE`
accepts.

```bash
localgate backends
```

## `localgate version`

Prints the installed version.

```bash
localgate version
```

## `localgate keys`

Creates and manages API keys.

### `localgate keys create`

Creates a key and prints it. The terminal shows it only this once; the dashboard can show it again
unless `LOCALGATE_API_KEY_REVEAL_ENABLED` is off.

| Option | Default | Description |
|---|---|---|
| `--name`, `-n` | *(required)* | A label, such as the app that will use the key. |
| `--rate-limit` | `LOCALGATE_DEFAULT_RATE_LIMIT_PER_MIN` (`60`) | Requests per minute. |
| `--models` | any | Allowed models, comma-separated. |
| `--max-tokens` | no limit | Longest reply, in tokens. |
| `--quota` | no limit | Tokens allowed per quota period. |
| `--quota-period` | `month` | `day` or `month`. |
| `--expires` | never | `30d`, `12h`, `2w` or a date such as `2026-12-31`. |
| `--max-concurrent` | no limit | Requests the key may have running at once. |
| `--store-conversations` / `--no-store-conversations` | store | Keep the key's conversations for memory. The gateway's owner can read them. |
| `--network` | `both` | Where the key works: `local`, `internet` or `both`. |

```bash
localgate keys create --name phone --models qwen2.5-coder:7b --quota 1000000 --expires 90d
```

### `localgate keys list`

Lists every key, active and revoked, with its id and limits. `--json` prints JSON.

```bash
localgate keys list --json
```

### `localgate keys update`

Changes a key's name or limits without reissuing it. Takes the key's id from `keys list` and only
the options you want to change, which are the same as [`keys create`](#localgate-keys-create)
(including `--name` / `-n` to rename the key). To remove a limit, pass `0` to `--max-tokens`,
`--quota` or `--max-concurrent`, `any` to `--models`, or `never` to `--expires`.

```bash
localgate keys update <id> --name ci-runner --rate-limit 120 --quota 0
```

### `localgate keys revoke`

Revokes a key. Its usage history is kept.

```bash
localgate keys revoke <id>
```

### `localgate keys usage`

Prints a key's request count, tokens and average latency as JSON. An unknown key ID
prints an error and exits with code 1; an existing unused key still reports zeros.

```bash
localgate keys usage <id>
```

## `localgate users`

Manages the accounts that sign in to the dashboard with an email and password.

### `localgate users create`

Creates an account. It always asks for the password, and for the email if `--email` is missing.

```bash
localgate users create --email you@example.com
```

### `localgate users list`

Lists the accounts and when each last signed in. `--json` prints JSON.

```bash
localgate users list
```

### `localgate users passwd`

Sets a new password for an account. It asks for the password.

```bash
localgate users passwd you@example.com
```

### `localgate users delete`

Deletes an account. Dashboard sessions that are still open end within 12 hours. To end them
sooner, run `localgate admin-key --rotate` and restart the gateway.

```bash
localgate users delete you@example.com
```

## `localgate admin-key`

Prints the admin key, which scripts use for the `/admin` API, and where it is set. `--rotate`
replaces it with a new one, which signs out the dashboard sessions. Restart the gateway
afterwards. API keys keep working, but the dashboard can no longer show the ones created before. If
the key is set in an environment variable or in `.env`, change it there instead.

```bash
localgate admin-key --rotate
```

## `localgate audit`

Lists recent admin actions: keys created, changed, revealed or revoked, sign-ins, and changes to
accounts.

| Option | Default | Description |
|---|---|---|
| `--limit`, `-n` | `30` | How many actions to show. |
| `--json` | off | Print JSON. |

```bash
localgate audit -n 100
```

## `localgate db`

Manages the database schema and connection. The gateway also runs pending migrations when it
starts. See [Database setup](database-setup.md).

### `localgate db upgrade`

Applies pending migrations. Safe to run again.

```bash
localgate db upgrade
```

### `localgate db init`

The same as `db upgrade`, for a new database.

```bash
localgate db init
```

### `localgate db current`

Prints the migration the database is at. Exits with 1 if it was never migrated.

```bash
localgate db current
```

### `localgate db set-url`

Tests a database URL and saves it. From then on every command and the gateway use it, even if
`LOCALGATE_DATABASE_URL` is set. Restart the gateway if it's running. The URL needs an async
driver.

```bash
localgate db set-url postgresql+asyncpg://user:pass@host/localgate
```

## `localgate discover`

Lists the gateways announced on this network. Needs `pip install 'localgate[discovery]'` here
and on the gateway. `--timeout` sets how many seconds to listen (default `3`).

```bash
localgate discover --timeout 10
```

Use `--json` to print a JSON array with each gateway’s name, URL and version. An empty result prints `[]` and exits with status 1.

## `localgate login`

Connects this machine to a gateway on another one. It checks the key first and saves the
connection for `localgate code`. You don't need it for a gateway on this machine.

| Option | Description |
|---|---|
| `--url` | The gateway's address, or its name from [`discover`](#localgate-discover). Required. |
| `--api-key` | An API key from that gateway, not its admin key. Optional; if omitted, `login` prompts for it without echoing. |

```bash
localgate login --url http://192.168.1.20:8000
```

## `localgate whoami`

Shows the gateway you're connected to, and your key's usage and limits there.

```bash
localgate whoami
```

## `localgate logout`

Forgets the saved gateway, so `localgate code` uses this machine's models again.

```bash
localgate logout
```

## `localgate code`

Runs the coding agent in the current directory. With a task it does that and exits; without one
it starts an interactive session, where `/help` lists the commands. The
[README](https://github.com/AnjalLLL/localgate#localgate-code) describes how the agent works.

| Option | Default | Description |
|---|---|---|
| `--dir`, `-C` | current directory | The project the agent may read and write. |
| `--model`, `-m` | `LOCALGATE_DEFAULT_MODEL`, then the config file | Model or alias to use. |
| `--remote` / `--local` | remote after `localgate login` | Use the models of the connected gateway, or this machine's. Files are always edited here. `--remote` implies `--no-memory`. |
| `--auto-approve` / `--no-auto-approve` | config file, else off | Create files and run common test, lint and read-only commands without asking. Overwriting and deleting files still ask. |
| `--plan` | off | Queue the writes and review them together. |
| `--auto-commit` | off | Commit the agent's changes after each turn, with the prefix `localgate-agent:`. |
| `--force` | off | Don't warn about uncommitted changes. |
| `--max-turns` | config file, else `20` | Tool-call turns before it gives up on a task. |
| `--no-memory` | off | Don't store or recall memory in this run. |
| `--no-commands` | off | Don't let the agent run commands, even in a sandbox. |
| `--no-mcp` | off | Don't connect to the servers in `~/.config/localgate/mcp_servers.json`. |
| `--allow-delegation` | off | Let the agent hand parts of a task to a sub-agent. |
| `--voice` | off | Read replies aloud. Needs `pip install 'localgate[voice]'`. |
| `--theme` | config file, else `sunrise` | `sunrise`, `dark`, `light` or `none`. Saved for next time. |
| `--no-color` | off | No colors. Setting `NO_COLOR` does the same. |

The config file is `~/.config/localgate/config.toml`; `/config` in a session changes it.

```bash
localgate code "add a health check to app.py" --auto-approve
```

With a task, the exit code tells a script what happened:

| Code | Meaning |
|---|---|
| 0 | Done. |
| 2 | Wrong usage, such as a `--dir` that isn't a directory. |
| 3 | Reached `--max-turns` without finishing. |
| 4 | A write was declined. |
| 5 | The backend rejected the request, for example because the model can't call tools. |
| 6 | The backend couldn't be reached. |
| 130 | Interrupted with Ctrl+C. |

## `localgate bench`

Measures how reliably models drive the coding agent.

### `localgate bench agent`

Runs the agent on small throwaway projects in temporary directories and checks the results on
disk.

| Option | Default | Description |
|---|---|---|
| `--model`, `-m` | `LOCALGATE_DEFAULT_MODEL` | Model to test. Repeat it to compare several. |
| `--task` | all | Run only the task or category with this name, such as `fix-bug` or `edit`. |
| `--json` | *(none)* | Also write the results to this file. |

```bash
localgate bench agent -m qwen2.5-coder:7b -m llama3.1:8b --json results.json
```

## `localgate voice`

Speech on this machine, with Piper and Whisper. Needs `pip install 'localgate[voice]'`. The
`LOCALGATE_VOICE_*` settings are in [Configuration](configuration.md#voice).

### `localgate voice status`

Shows which voice support is installed and which voices are downloaded.

```bash
localgate voice status
```

### `localgate voice download`

Downloads a [Piper voice](https://huggingface.co/rhasspy/piper-voices). Without a name it takes
`LOCALGATE_VOICE_TTS_VOICE` (`en_US-lessac-medium`).

```bash
localgate voice download en_US-lessac-medium
```

### `localgate voice say`

Reads a text aloud. `--voice`, `-v` picks the voice, and `--out`, `-o` writes a WAV file instead
of playing it.

```bash
localgate voice say "Hello from localgate" -o hello.wav
```

### `localgate voice listen`

Prints what you say into the microphone until you press Enter, or what is said in an audio file.
`--language`, `-l` sets the language, such as `en` or `hi`; otherwise Whisper detects it.

```bash
localgate voice listen recording.wav -l en
```
