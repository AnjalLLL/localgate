"""docs/configuration.md documents every Settings field."""

from pathlib import Path

import pytest

from localgate.config import Settings

PAGE = (Path(__file__).resolve().parents[2] / "docs" / "configuration.md").read_text(
    encoding="utf-8"
)
#: Set by `localgate serve --public`, not by users; see behind_tunnel in config.py.
SKIPPED = {"behind_tunnel"}


@pytest.mark.parametrize("field", sorted(set(Settings.model_fields) - SKIPPED))
def test_every_setting_is_documented(field):
    assert f"`LOCALGATE_{field.upper()}`" in PAGE
