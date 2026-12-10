"""人が読む要約に載せる，等幅の文字の表．"""

from __future__ import annotations

from typing import Any


def format_table(header: list[str], rows: list[list[Any]], *, total: list[Any] | None = None) -> str:
    """左端の列は左寄せ，ほかは右寄せの等幅の表．``total`` があれば罫線の下に付ける．"""
    body = [[str(c) for c in r] for r in rows]
    foot = [str(c) for c in total] if total is not None else None
    head = [str(c) for c in header]
    widths = [max(len(r[i]) for r in [head, *body, *([foot] if foot else [])]) for i in range(len(head))]

    def line(r: list[str]) -> str:
        return "  ".join(c.ljust(widths[i]) if i == 0 else c.rjust(widths[i]) for i, c in enumerate(r))

    rule = "  ".join("-" * w for w in widths)
    out = [line(head), rule, *[line(r) for r in body]]
    if foot:
        out += [rule, line(foot)]
    return "\n".join(out)
