"""LM Studio adapter.

LM Studio's local server speaks the OpenAI API on port 1234, embeddings included,
so this is a pass-through with its default port. The server is off until it is
started from the app's Developer tab or with ``lms server start``.
"""

from __future__ import annotations

from localgate.backends.openai_compat import OpenAICompatBackend


class LMStudioBackend(OpenAICompatBackend):
    name = "lmstudio"
    default_base_url = "http://localhost:1234"
