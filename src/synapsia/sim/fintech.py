"""A synthetic consumer-credit network with hidden causes.

The simulator plays the role of a fintech operator. SynapsIA never sees the
hidden variables below; it only sees what a real operator would record:
installments falling due, payments arriving (late or partial) and the
reminders its own agents send.

Hidden ground truth
-------------------
* **Sector shock.** On ``shock_day`` a share of the borrowers in one sector
  start to deteriorate: their payments get later and smaller until they stop
  paying.
* **Background deterioration**, some of which recovers on its own (these are
  the cases that tempt any detector into false alarms), and a small rate of
  sudden defaults with no warning at all.
* **Contagion.** A default makes other borrowers in the same zone a little
  more likely to start deteriorating.
* **Reminders.** A reminder two days before the due date makes borrowers who
  depend on a mid-month payday pay about ``reminder_effect`` days earlier. It
  does nothing for other borrowers. A reminder on the due date and a
  "friendly tone" reminder do nothing for anyone.

Default means reaching ``default_dpd`` days past due on an installment.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

SECTORS = ["retail", "food", "transport", "services", "construction"]

def true_effect(hypothesis: str | None, payday: bool, reminder_effect: float = -3.0) -> float:
    """Hidden truth: only the reminder two days before, and only for payday
    borrowers, changes anything."""
    if hypothesis == "reminder_2d_before" and payday:
        return reminder_effect
    return 0.0


@dataclass
class Borrower:
    id: int
    sector: str
    zone: int
    payday: bool
    due_day: int
    amount: float
    late_mean: float
    late_sd: float
    health: float = 0.0  # 0 healthy, 1 stopped paying
    rate: float = 0.0  # daily change of health
    peak: float = 1.0  # transient episodes recover after reaching this
    defaulted_at: int | None = None
    max_health: float = 0.0  # hidden: how bad it ever got

    @property
    def node(self) -> str:
        return f"borrower:{self.id}"

    @property
    def segment(self) -> str:
        return "payday" if self.payday else "regular"


@dataclass
class Installment:
    key: str
    borrower: int
    due: int
    pay_day: int | None
    ratio: float
    arm: str | None = None
    round: int | None = None
    law: str | None = None
    shift: int = 0  # hidden: how many days a reminder actually moved this payment


@dataclass
class FintechWorld:
    seed: int = 0
    n: int = 2000
    days: int = 240
    zones: int = 25
    shock_day: int = 100
    shock_sector: str = "transport"
    shock_share: float = 0.35
    background_rate: float = 0.0004
    sudden_rate: float = 0.00015
    transient_share: float = 0.5
    contagion: float = 0.06
    reminder_effect: float = -3.0
    default_dpd: int = 60
    rng: random.Random = field(init=False)
    borrowers: list[Borrower] = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        r = self.rng
        self.borrowers = []
        for i in range(self.n):
            payday = r.random() < 0.6
            self.borrowers.append(
                Borrower(
                    id=i,
                    sector=r.choice(SECTORS),
                    zone=r.randrange(self.zones),
                    payday=payday,
                    due_day=r.randint(1, 28),
                    amount=round(r.uniform(100, 400), 2),
                    late_mean=r.uniform(-2, 3) + (2.0 if payday else 0.0),
                    late_sd=r.uniform(1.0, 2.5),
                )
            )

    # --- hidden dynamics ---------------------------------------------------

    def _start_deteriorating(self, b: Borrower, fast: bool = False) -> None:
        if b.rate > 0 or b.defaulted_at is not None or b.health >= 1.0:
            return
        b.rate = self.rng.uniform(0.012, 0.025) if fast else self.rng.uniform(0.008, 0.018)
        b.peak = self.rng.uniform(0.35, 0.6) if self.rng.random() < self.transient_share else 1.0

    def advance(self, t: int) -> list[Borrower]:
        """Move hidden health one day. Returns borrowers that stopped paying
        suddenly today (used by the contagion rule)."""
        r = self.rng
        if t == self.shock_day:
            for b in self.borrowers:
                if b.sector == self.shock_sector and r.random() < self.shock_share:
                    self._start_deteriorating(b, fast=True)
                    b.peak = 1.0
        for b in self.borrowers:
            if b.defaulted_at is not None:
                continue
            if b.rate == 0 and r.random() < self.background_rate:
                self._start_deteriorating(b)
            if b.rate == 0 and b.health == 0 and r.random() < self.sudden_rate:
                b.health = 1.0
            if b.rate > 0:
                b.health = min(1.0, b.health + b.rate)
                if b.health >= b.peak and b.peak < 1.0:
                    b.rate = -abs(b.rate)
            elif b.rate < 0:
                b.health = max(0.0, b.health + b.rate)
                if b.health == 0.0:
                    b.rate = 0.0
            b.max_health = max(b.max_health, b.health)
        return []

    def on_default(self, b: Borrower) -> None:
        for other in self.borrowers:
            if other.zone == b.zone and other.id != b.id and self.rng.random() < self.contagion:
                self._start_deteriorating(other)

    # --- what the operator sees ------------------------------------------------

    def make_installment(self, b: Borrower, due: int, arm: str | None) -> Installment:
        """Plan an installment. Its pay day ignores any reminder: a reminder
        only changes it if it is actually sent (see ``apply_reminder``)."""
        r = self.rng
        if b.health >= 0.9:
            pay_day = None
        else:
            late = r.gauss(b.late_mean + 30.0 * b.health, b.late_sd)
            pay_day = due + max(-5, round(late))
        ratio = 1.0
        if b.health > 0.3:
            ratio = max(0.1, min(1.0, 1.0 - 0.7 * b.health + r.gauss(0, 0.05)))
        return Installment(f"{b.id}:{due}", b.id, due, pay_day, round(ratio, 3), arm)

    def apply_reminder(self, b: Borrower, inst: Installment, hypothesis: str, today: int) -> int | None:
        """A reminder was sent today. Returns the new pay day, if it moved."""
        effect = true_effect(hypothesis, b.payday, self.reminder_effect)
        if inst.pay_day is None or effect == 0 or inst.pay_day <= today:
            return None
        new = max(today, inst.pay_day + round(effect))
        inst.shift = new - inst.pay_day
        inst.pay_day = new
        return inst.pay_day
