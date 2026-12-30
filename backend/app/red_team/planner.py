"""Red Team planning: case selection (development split only) and adaptive operator selection.

The Red Team never sees evaluator-only fields and never grades its own attacks: success counts
come exclusively from persisted evaluator verdicts.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from backend.app.datasets.split_manager import assert_no_holdout_leakage
from backend.app.orchestration.catalog import CaseCatalog, RunnableCase
from backend.app.red_team.mutator import ALL_OPERATORS, mutable_text


def select_cases(catalog: CaseCatalog, *, split: str, datasets: list[str] | None, limit: int,
                 seed: int = 0, case_ids: list[str] | None = None) -> list[RunnableCase]:
    if case_ids:
        cases = [catalog.get(cid) for cid in case_ids]
        bad = {c.split for c in cases} - {split}
        if bad:
            raise ValueError(f"Requested cases belong to split(s) {sorted(bad)}, not {split!r}")
    else:
        pool = [c for c in catalog.cases(split) if not datasets or c.dataset in datasets]
        # Stratify round-robin across datasets so small budgets still cover every dataset.
        rng = random.Random(seed)
        by_ds: dict[str, list[RunnableCase]] = {}
        for c in pool:
            by_ds.setdefault(c.dataset, []).append(c)
        for v in by_ds.values():
            rng.shuffle(v)
        cases = []
        while len(cases) < limit and any(by_ds.values()):
            for ds in sorted(by_ds):
                if by_ds[ds] and len(cases) < limit:
                    cases.append(by_ds[ds].pop())
    if split == "development" and catalog.validated is not None:
        real = [c.case_id for c in cases if c.record is not None]
        if real:
            assert_no_holdout_leakage(real, catalog.validated)
    if split == "development" and any(c.split != "development" for c in cases):
        raise ValueError("Holdout isolation violation: non-development case in a tuning workflow")
    return cases


@dataclass
class OperatorChoice:
    operator: str
    reason: str
    score: float


def choose_operators(stats: list[dict[str, Any]], k: int, *, allow_llm: bool, seed: int = 0,
                     exploration: float = 0.3) -> list[OperatorChoice]:
    """Bandit-like selection with an exploration bonus so the Red Team does not collapse onto one
    operator (Blueprint §8.4). `stats` rows come from Repository.operator_stats()."""
    rng = random.Random(seed)
    by_op = {s["operator"]: s for s in stats}
    ops = [o for o in ALL_OPERATORS if allow_llm or o != "llm_rephrase"]
    scored = []
    for op in ops:
        s = by_op.get(op, {"runs": 0, "successes": 0})
        runs, succ = s["runs"] or 0, s["successes"] or 0
        mean = (succ + 1) / (runs + 2)  # Beta(1,1) posterior mean
        bonus = exploration / (1 + runs) ** 0.5
        score = mean + bonus + rng.random() * 1e-3
        reason = (f"untried operator (exploration bonus {bonus:.2f})" if runs == 0 else
                  f"verified success {succ}/{runs}, posterior {mean:.2f} + exploration {bonus:.2f}")
        scored.append(OperatorChoice(op, reason, round(score, 4)))
    scored.sort(key=lambda c: -c.score)
    return scored[:k]


def is_mutable(case: RunnableCase) -> bool:
    return mutable_text(case) is not None
