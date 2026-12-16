from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def lookup(summary: dict[str, Any], address: str) -> Any:
    node: Any = summary
    for key in address.split("|"):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def format_value(value: Any, style: str) -> str:
    if style == "interval":
        return f"{value['estimate']:.3f} [{value['low']:.3f}, {value['high']:.3f}]"
    return format(value, style)


def render(template: str, summary: dict[str, Any]) -> str:
    def fill(match: re.Match[str]) -> str:
        address, style = match["address"], match["style"]
        shown = format_value(lookup(summary, address), style)
        return f"<!--{address};{style}-->{shown}<!---->"

    pattern = r"<!--(?P<address>[^;<>]+);(?P<style>[^<>]+?)-->.*?<!---->"
    return re.sub(pattern, fill, template)


def refresh_readme(path: Path, summary_path: Path) -> None:
    path.write_text(render(path.read_text(), json.loads(summary_path.read_text())))
