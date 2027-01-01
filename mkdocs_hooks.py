"""Build-time clean-up for the docs site.

Docstrings use Sphinx roles (``:class:`Batch```), which editors understand and Markdown does
not: it prints ``:class:`` in front of the name. This drops the role and keeps the name.
"""

from __future__ import annotations

import re
from typing import Any

_ROLE = re.compile(r":(?:attr|class|data|exc|func|meth|mod|obj):<code>(~?)([^<]*)</code>")


def _name(match: re.Match[str]) -> str:
    short, target = match.groups()
    return f"<code>{target.rsplit('.', 1)[-1] if short else target}</code>"


def on_page_content(html: str, **_: Any) -> str:
    return _ROLE.sub(_name, html).replace("::</p>", ":</p>")
