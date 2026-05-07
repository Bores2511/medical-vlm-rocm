"""Text-generation metrics for radiology reports.

Implements wrappers around standard generation metrics. Clinical-specific
metrics such as RadGraph-F1 require additional dependencies and are
implemented in `eval/radgraph_score.py`.
"""
from __future__ import annotations

from typing import Dict, List


def _safe_import_nltk():
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        return corpus_bleu, SmoothingFunction
    except ImportError as e:
        raise ImportError(
            "nltk is required for BLEU. Install with `pip install nltk`."
        ) from e


def bleu_n(refs: List[str], hyps: List[str], n: int = 4) -> float:
    corpus_bleu, SmoothingFunction = _safe_import_nltk()
    weights = tuple([1.0 / n] * n + [0.0] * (4 - n))
    sm = SmoothingFunction().method1
    tokenized_refs = [[r.split()] for r in refs]
    tokenized_hyps = [h.split() for h in hyps]
    return corpus_bleu(tokenized_refs, tokenized_hyps, weights=weights,
                       smoothing_function=sm)


def rouge_l(refs: List[str], hyps: List[str]) -> float:
    try:
        from rouge_score import rouge_scorer
    except ImportError as e:
        raise ImportError(
            "rouge-score is required. Install with `pip install rouge-score`."
        ) from e
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)]
    return sum(scores) / max(len(scores), 1)


def compute_text_metrics(refs: List[str], hyps: List[str]) -> Dict[str, float]:
    assert len(refs) == len(hyps), "Mismatched refs/hyps length"
    return {
        "bleu1": bleu_n(refs, hyps, n=1),
        "bleu4": bleu_n(refs, hyps, n=4),
        "rougeL": rouge_l(refs, hyps),
    }
