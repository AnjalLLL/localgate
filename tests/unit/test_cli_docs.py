"""docs/cli.md has a section for every command, and only options that exist."""

import re
from pathlib import Path

import pytest
from typer.main import get_command

from localgate.cli import app

PAGE = (Path(__file__).resolve().parents[2] / "docs" / "cli.md").read_text(encoding="utf-8")
#: Heading ("localgate keys create") -> the text up to the next heading.
SECTIONS = dict(re.findall(r"^##+ `(localgate [^`]+)`\n(.*?)(?=^##|\Z)", PAGE, re.M | re.S))


def _commands(command, path="localgate"):
    for name, sub in command.commands.items():
        yield f"{path} {name}", sub
        if hasattr(sub, "commands"):
            yield from _commands(sub, f"{path} {name}")


COMMANDS = dict(_commands(get_command(app)))


def test_every_command_has_a_section_and_every_section_a_command():
    assert set(SECTIONS) == set(COMMANDS)


@pytest.mark.parametrize("name", [n for n, c in COMMANDS.items() if not hasattr(c, "commands")])
def test_the_example_uses_options_the_command_has(name):
    options = {o for p in COMMANDS[name].params for o in (*p.opts, *p.secondary_opts)}
    examples = re.findall(rf"^{re.escape(name)}\b.*$", SECTIONS[name], re.M)
    assert examples
    for example in examples:
        assert set(re.findall(r"(?<!\S)--?[a-zA-Z][\w-]*", example)) <= options


@pytest.mark.parametrize("name", list(SECTIONS))
def test_option_tables_only_list_options_the_command_has(name):
    options = {o for p in COMMANDS[name].params for o in (*p.opts, *p.secondary_opts)}
    first_cells = re.findall(r"^\| (`-[^|]*)\|", SECTIONS[name], re.M)
    assert set(re.findall(r"`(-[\w-]+)`", " ".join(first_cells))) <= options
