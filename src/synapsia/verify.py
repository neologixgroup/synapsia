"""The confidence layer: an agent may only say what its findings support.

A :class:`Statement` is a sentence plus the ids of the findings it relies
on. :func:`check` finds every number written in the sentence and accepts it
only if one of those findings contains a value that, rounded the way the
sentence writes it, gives the same number (directly, as an absolute value, or
as a percentage of a share). A sentence with a number nothing supports is
blocked, and so is a sentence that cites a finding that does not exist.

The check is deliberately strict and simple: it does not understand
language, so it cannot be talked round. It also cannot judge whether a true
number is used in a misleading way; that is what the evidence links are for.

Numbers are read in Spanish notation first: ``36.385`` and ``1.000`` are
thousands (a dot followed by groups of exactly three digits), ``2,89`` and
``10,5`` are decimals. ``2.89`` is also read as a decimal, and ``36.385,5`` or
``36,385.5`` take the last separator as the decimal one.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

_NUMBER = re.compile(r"(?<![\w])\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class Statement:
    text: str
    refs: tuple[str, ...] = ()
    role: str = "line"  # "heading", "line" or "note"; a hint for the interface
    names: tuple[str, ...] = ()  # proper names in the text ("la zona 13"): their digits are not claims


@dataclass(frozen=True)
class Check:
    ok: bool
    unsupported: tuple[str, ...] = ()
    unknown_refs: tuple[str, ...] = ()


def parse_number(token: str) -> tuple[float, int]:
    """Value and number of decimals written, for one numeric token."""
    seps = [c for c in token if c in ".,"]
    if not seps:
        return float(token), 0
    parts = re.split(r"[.,]", token)
    if len(set(seps)) == 1 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3 and (len(parts) > 2 or seps[0] == "."):
        # thousands groups: 36.385, 1.000, 2.000.000 (a lone "2,000" is read as a decimal)
        return float("".join(parts)), 0
    if len(set(seps)) == 2:
        # 36.385,5 or 36,385.5: the last separator is the decimal one
        dec = token[-1 - token[::-1].index(seps[-1]):]
        whole = token[: len(token) - len(dec)]
        return float(re.sub(r"[.,]", "", whole) + "." + dec[1:]), len(dec) - 1
    whole, _, dec = token.replace(",", ".").rpartition(".")
    return float(whole.replace(".", "") + "." + dec), len(dec)


def numbers_in(text: str) -> list[tuple[str, float, int]]:
    return [(m.group(0), *parse_number(m.group(0))) for m in _NUMBER.finditer(text)]


def _values(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            yield float(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from _values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _values(v)


def supported(value: float, decimals: int, facts: Iterable[float]) -> bool:
    """True if some fact, written with ``decimals`` decimals, reads as
    ``value`` (as is, as an absolute value, or as a percentage)."""
    target = round(value, decimals)
    for f in facts:
        for candidate in (abs(f), abs(f) * 100):
            if abs(round(candidate + 1e-9, decimals) - target) < 1e-9:
                return True
    return False


def check(statement: Statement, findings: Mapping[str, Any]) -> Check:
    """Check one statement against the findings it cites.

    ``findings`` maps an id to an object with a ``facts`` mapping (a
    :class:`synapsia.findings.Finding`) or to a plain mapping of facts.
    """
    unknown = tuple(r for r in statement.refs if r not in findings)
    facts: list[float] = []
    for r in statement.refs:
        if r in findings:
            f = findings[r]
            facts.extend(_values(getattr(f, "facts", f)))
    text = statement.text
    for name in statement.names:
        text = text.replace(name, " ")
    bad = tuple(tok for tok, value, dec in numbers_in(text) if not supported(value, dec, facts))
    return Check(ok=not bad and not unknown, unsupported=bad, unknown_refs=unknown)


@dataclass
class Gate:
    """Runs every statement through :func:`check` and keeps a record of what
    was blocked, so an interface can say how many sentences were stopped."""

    findings: Mapping[str, Any]
    passed: int = 0
    blocked: list[tuple[Statement, Check]] = field(default_factory=list)

    def filter(self, statements: Iterable[Statement]) -> list[Statement]:
        out = []
        for s in statements:
            c = check(s, self.findings)
            if c.ok:
                self.passed += 1
                out.append(s)
            else:
                self.blocked.append((s, c))
        return out
