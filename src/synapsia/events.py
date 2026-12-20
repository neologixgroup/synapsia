"""Exact memory: an append-only, hash-chained and signed event log.

Every fact SynapsIA knows enters as an event. Events are never updated or
deleted. Each event carries the hash of the previous one and an HMAC
signature from the source that produced it, so any change to the history
is detectable by anyone holding the log and the source keys.

What the chain can and cannot prove
-----------------------------------
A hash chain proves that nothing *inside* the history was changed. It cannot,
by itself, prove that nothing was cut off the *end*. For that, publish or sign
the ``head()`` (length and last hash) somewhere the log's owner cannot rewrite
(a client, an auditor, a timestamping service) and pass it to ``verify``.

Version 0.1 signs with HMAC-SHA256 (a shared secret per source). Public-key
signatures per device are planned for a later version.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

GENESIS = "0" * 64


def canonical(payload: dict[str, Any]) -> str:
    """The exact text that is hashed. Stored as is, so verification never
    depends on how a database re-encodes numbers or orders keys."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


@dataclass(frozen=True)
class Event:
    """A single immutable fact.

    seq      position in the log (0-based)
    t        time of the fact, as a float (the simulator uses days)
    kind     what happened, e.g. "payment", "action", "law_confirmed"
    node     the entity the fact is about, e.g. "borrower:42"
    source   who produced it (a system, a device, an agent)
    prev     hash of the previous event
    body     canonical JSON of everything above plus the data: what is hashed
    hash     sha256 of ``body``
    sig      HMAC of the hash with the source key
    """

    seq: int
    t: float
    kind: str
    node: str
    source: str
    prev: str
    body: str
    hash: str
    sig: str

    @property
    def data(self) -> dict[str, Any]:
        """A fresh copy of the fact's data; changing it changes nothing."""
        return json.loads(self.body)["data"]

    def row(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "t": self.t,
            "kind": self.kind,
            "node": self.node,
            "source": self.source,
            "prev": self.prev,
            "body": self.body,
            "hash": self.hash,
            "sig": self.sig,
        }


class TamperError(Exception):
    """Raised when the log fails verification."""


def verify_rows(
    rows: Iterable[dict[str, Any]],
    keys: dict[str, bytes],
    head: tuple[int, str] | None = None,
) -> int:
    """Verify an exported log (for example after moving it to another system).

    Returns the number of events. Raises TamperError at the first problem.
    ``head`` is a (length, last hash) pair obtained from a trusted place; with
    it, cutting events off the end is detected too.
    """
    prev = GENESIS
    n = 0
    last_t = -math.inf
    for i, r in enumerate(rows):
        n = i + 1
        try:
            body = json.loads(r["body"])
        except (KeyError, ValueError) as exc:
            raise TamperError(f"event {i}: unreadable body") from exc
        if canonical(body) != r["body"]:
            raise TamperError(f"event {i}: body is not canonical")
        for f in ("seq", "t", "kind", "node", "source", "prev"):
            if body.get(f) != r.get(f):
                raise TamperError(f"event {i}: field {f} does not match the signed body")
        if body["seq"] != i:
            raise TamperError(f"event {i}: sequence broken")
        if body["prev"] != prev:
            raise TamperError(f"event {i}: chain broken")
        if not math.isfinite(body["t"]) or body["t"] < last_t:
            raise TamperError(f"event {i}: time out of order")
        if hashlib.sha256(r["body"].encode()).hexdigest() != r["hash"]:
            raise TamperError(f"event {i}: content does not match its hash")
        key = keys.get(body["source"])
        if key is None:
            raise TamperError(f"event {i}: unknown source {body['source']!r}")
        expected = hmac.new(key, r["hash"].encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, r["sig"]):
            raise TamperError(f"event {i}: bad signature")
        prev = r["hash"]
        last_t = body["t"]
    if head is not None:
        length, last_hash = head
        if n != length or prev != (last_hash if length else GENESIS):
            raise TamperError(f"log does not match the trusted head: {n} events vs {length}")
    return n


@dataclass
class EventLog:
    """In-memory append-only log. A PostgreSQL schema with the same
    guarantees lives in ``sql/001_synapsia_core.sql``."""

    keys: dict[str, bytes] = field(default_factory=dict)
    _events: list[Event] = field(default_factory=list)

    def register_source(self, source: str, key: bytes) -> None:
        if source in self.keys:
            raise ValueError(f"source {source!r} already registered")
        if len(key) < 8:
            raise ValueError("use a key of at least 8 bytes")
        self.keys[source] = key

    def append(self, t: float, kind: str, node: str, data: dict[str, Any], source: str) -> Event:
        if source not in self.keys:
            raise PermissionError(f"unknown source {source!r}: register it first")
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("t must be a finite number")
        if self._events and t < self._events[-1].t:
            raise ValueError("events must be appended in time order")
        prev = self._events[-1].hash if self._events else GENESIS
        payload = {
            "seq": len(self._events),
            "t": t,
            "kind": kind,
            "node": node,
            "source": source,
            "prev": prev,
            "data": data,
        }
        body = canonical(payload)
        digest = hashlib.sha256(body.encode()).hexdigest()
        sig = hmac.new(self.keys[source], digest.encode(), hashlib.sha256).hexdigest()
        ev = Event(payload["seq"], t, kind, node, source, prev, body, digest, sig)
        self._events.append(ev)
        return ev

    def head(self) -> tuple[int, str]:
        """(length, last hash): publish or sign this to detect truncation."""
        return len(self._events), (self._events[-1].hash if self._events else GENESIS)

    def verify(self, head: tuple[int, str] | None = None) -> None:
        """Check the whole chain. Raises TamperError at the first bad event."""
        verify_rows(self.export(), self.keys, head)

    def export(self) -> list[dict[str, Any]]:
        """Full export with hashes and signatures: the exit plan. Anyone with
        the rows and the source keys can verify it with ``verify_rows``."""
        return [e.row() for e in self._events]

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)

    def __getitem__(self, i: int) -> Event:
        return self._events[i]

    def by_node(self, node: str) -> list[Event]:
        return [e for e in self._events if e.node == node]
