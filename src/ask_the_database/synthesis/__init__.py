"""Enterprise Task Synthesis primitives adapted from SQL-Zero (arXiv:2609.04697).

Provides AST-based Masked-SQL-Template deduplication, Gold-Subgraph DDL table extraction,
and Solver-Relative Difficulty Gating d(k) for AskTheDatabase's Phase 6 enterprise pipeline.
"""

from ask_the_database.synthesis.difficulty_gate import (
    ChallengerRewardBreakdown,
    DifficultyGate,
    DifficultyGateResult,
)
from ask_the_database.synthesis.enterprise_synthesizer import (
    BoundedMutationReport,
    BoundedSliceMutationVerifier,
    EnterpriseTaskSynthesizer,
    SubgraphSchemaSampler,
    TableMetadata,
)
from ask_the_database.synthesis.sql_template_masker import (
    SQLTemplateAnalysis,
    SQLTemplateMasker,
)

__all__ = [
    "BoundedMutationReport",
    "BoundedSliceMutationVerifier",
    "ChallengerRewardBreakdown",
    "DifficultyGate",
    "DifficultyGateResult",
    "EnterpriseTaskSynthesizer",
    "SQLTemplateAnalysis",
    "SQLTemplateMasker",
    "SubgraphSchemaSampler",
    "TableMetadata",
]
