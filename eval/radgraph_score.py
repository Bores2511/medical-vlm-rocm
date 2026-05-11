"""Clinical-fidelity scoring via RadGraph-F1.

Reference: Jain et al., RadGraph-F1 (Delbrouck et al., 2022). This module is
a thin wrapper around the `radgraph` python package; if the package is not
installed an informative error is raised at call time, allowing the rest of
the evaluation pipeline to run on environments without it.
"""
from __future__ import annotations

from typing import List


def radgraph_f1(refs: List[str], hyps: List[str]) -> float:
    try:
        from radgraph import F1RadGraph
    except ImportError as e:
        raise ImportError(
            "The `radgraph` package is required for RadGraph-F1. "
            "Install via: pip install radgraph"
        ) from e

    scorer = F1RadGraph(reward_level="partial")
    score, _, _, _ = scorer(hyps=hyps, refs=refs)
    return float(score)
