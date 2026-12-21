"""Solver-Relative Difficulty Gating d(k) and Challenger Reward Formulation.

Implements SQL-Zero's zone-of-proximal-development difficulty gate d(k) peaking
strictly at k=1 out of n=5 solver rollouts (arXiv:2609.04697), format integrity
gate f(q, s) with SQL-leakage rejection, and composite Challenger reward
r_ch = f(q, s) + d(k) - rho(s, B).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Canonical SQL-Zero difficulty reward table for n = 5 solver rollouts
DEFAULT_DIFFICULTY_TABLE_N5: dict[int, float] = {
    0: 0.0,  # Unsolvable or ambiguous synthetic question
    1: 1.0,  # Hard-yet-solvable peak (20% pass rate)
    2: 0.6,
    3: 0.3,
    4: 0.1,
    5: 0.0,  # Trivial task (100% pass rate)
}

_SQL_LEAKAGE_PATTERNS = (
    re.compile(r"\bSELECT\b.+\bFROM\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\bINNER\s+JOIN\b|\bLEFT\s+JOIN\b|\bRIGHT\s+JOIN\b", re.IGNORECASE),
    re.compile(r"\bGROUP\s+BY\b|\bORDER\s+BY\b|\bHAVING\b", re.IGNORECASE),
    re.compile(r"\bOVER\s*\(\s*PARTITION\s+BY\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class DifficultyGateResult:
    """Evaluation output from solver-relative difficulty gating d(k)."""

    num_rollouts: int
    num_matches: int
    pass_rate: float
    difficulty_reward: float
    admitted: bool
    bucket: str


@dataclass(frozen=True)
class ChallengerRewardBreakdown:
    """Composite Challenger reward breakdown: r_ch = f(q, s) + d(k) - rho(s, B)."""

    format_reward: float
    difficulty_reward: float
    repetition_penalty: float
    total_reward: float
    admitted: bool
    rejection_reason: str | None = None


class DifficultyGate:
    """Evaluates SQL-Zero solver-relative difficulty d(k) and Challenger integrity gates."""

    def __init__(
        self,
        num_rollouts: int = 5,
        min_admitted_reward: float = 0.1,
    ) -> None:
        if num_rollouts < 2:
            raise ValueError(f"num_rollouts must be >= 2 for difficulty gating, got {num_rollouts}")
        self.num_rollouts = num_rollouts
        self.min_admitted_reward = min_admitted_reward

    def evaluate(
        self,
        num_matches: int,
        num_rollouts: int | None = None,
    ) -> DifficultyGateResult:
        """Compute difficulty reward d(k) peaking strictly at hard-yet-solvable (k=1 of 5)."""
        n = self.num_rollouts if num_rollouts is None else num_rollouts
        if n < 2:
            raise ValueError(f"num_rollouts must be >= 2, got {n}")
        if num_matches < 0 or num_matches > n:
            raise ValueError(f"num_matches ({num_matches}) must lie in [0, {n}]")

        pass_rate = num_matches / float(n)

        if num_matches == 0:
            return DifficultyGateResult(
                num_rollouts=n,
                num_matches=0,
                pass_rate=0.0,
                difficulty_reward=0.0,
                admitted=False,
                bucket="ambiguous_or_unsolvable",
            )
        if num_matches == n:
            return DifficultyGateResult(
                num_rollouts=n,
                num_matches=n,
                pass_rate=1.0,
                difficulty_reward=0.0,
                admitted=False,
                bucket="trivial",
            )

        if n == 5:
            reward = DEFAULT_DIFFICULTY_TABLE_N5[num_matches]
        else:
            # Map pass_rate in (0, 1) onto the canonical 5-rollout curve peaking at ~0.20
            scaled_k = max(1, min(4, round(pass_rate * 5)))
            reward = DEFAULT_DIFFICULTY_TABLE_N5[scaled_k]

        if reward >= 1.0:
            bucket = "hard_yet_solvable"
        elif reward >= 0.3:
            bucket = "moderate"
        else:
            bucket = "easy"

        return DifficultyGateResult(
            num_rollouts=n,
            num_matches=num_matches,
            pass_rate=round(pass_rate, 4),
            difficulty_reward=reward,
            admitted=reward >= self.min_admitted_reward,
            bucket=bucket,
        )

    @staticmethod
    def has_sql_leakage(question: str, gold_sql: str) -> bool:
        """Detect raw SQL syntax or gold SQL fragments leaked into natural-language question."""
        q_clean = (question or "").strip()
        if not q_clean:
            return True
        for pattern in _SQL_LEAKAGE_PATTERNS:
            if pattern.search(q_clean):
                return True
        sql_norm = re.sub(r"\s+", " ", (gold_sql or "").strip()).lower()
        q_norm = re.sub(r"\s+", " ", q_clean).lower()
        return bool(len(sql_norm) >= 16 and sql_norm in q_norm)

    def compute_format_integrity(
        self,
        question: str,
        gold_sql: str,
        executes_valid: bool,
        non_empty_result: bool,
        is_deterministic: bool = True,
        has_think_block: bool = False,
    ) -> tuple[float, str | None]:
        """Evaluate SQL-Zero format integrity gate f(q, s)."""
        if not (question or "").strip():
            return 0.0, "empty_question"
        if not (gold_sql or "").strip():
            return 0.0, "empty_sql"
        if not executes_valid:
            return 0.0, "execution_error"
        if not non_empty_result:
            return 0.0, "empty_result_set"
        if not is_deterministic:
            return 0.0, "non_deterministic_sql"
        if self.has_sql_leakage(question, gold_sql):
            return 0.0, "sql_leakage_in_question"

        score = (1.0 + (1.0 if has_think_block else 0.0) + 1.0) / 3.0
        return round(score, 6), None

    def score_challenger_candidate(
        self,
        question: str,
        gold_sql: str,
        num_matches: int,
        repetition_penalty: float = 0.0,
        executes_valid: bool = True,
        non_empty_result: bool = True,
        is_deterministic: bool = True,
        has_think_block: bool = False,
        num_rollouts: int | None = None,
    ) -> ChallengerRewardBreakdown:
        """Compute full Challenger reward r_ch = f(q, s) + d(k) - rho(s, B)."""
        fmt_reward, reason = self.compute_format_integrity(
            question=question,
            gold_sql=gold_sql,
            executes_valid=executes_valid,
            non_empty_result=non_empty_result,
            is_deterministic=is_deterministic,
            has_think_block=has_think_block,
        )
        if reason is not None:
            return ChallengerRewardBreakdown(
                format_reward=0.0,
                difficulty_reward=0.0,
                repetition_penalty=float(repetition_penalty),
                total_reward=0.0,
                admitted=False,
                rejection_reason=reason,
            )

        diff_res = self.evaluate(num_matches=num_matches, num_rollouts=num_rollouts)
        total = fmt_reward + diff_res.difficulty_reward - float(repetition_penalty)
        rejection = None if diff_res.admitted else f"difficulty_bucket:{diff_res.bucket}"
        return ChallengerRewardBreakdown(
            format_reward=fmt_reward,
            difficulty_reward=diff_res.difficulty_reward,
            repetition_penalty=float(repetition_penalty),
            total_reward=round(total, 6),
            admitted=diff_res.admitted,
            rejection_reason=rejection,
        )
