"""The API page is laid out by hand, so it has to be held to what the package exports."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import insitubatch

API = Path(__file__).resolve().parents[1] / "docs" / "api.md"


def test_every_public_name_is_on_the_api_page_exactly_once() -> None:
    listed = Counter(re.findall(r"^::: insitubatch\.(\w+)$", API.read_text(), re.M))
    assert listed == Counter(insitubatch.__all__)


def test_every_public_name_has_a_docstring() -> None:
    """mkdocstrings drops an undocumented member from the page without a warning.

    A dataclass or an alias inherits a generated ``__doc__``, so only an empty one counts.
    """
    missing = [n for n in insitubatch.__all__ if not getattr(insitubatch, n).__doc__]
    assert missing == []
