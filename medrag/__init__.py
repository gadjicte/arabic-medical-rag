"""Hybrid Arabic medical retrieval with a deterministic answerability gate.

The package is organised so that each stage can be used on its own:

    medrag.data        dataset download, cleaning, deduplication, held-out split
    medrag.arabic      Arabic text normalisation and light stemming
    medrag.embeddings  swappable embedding backends
    medrag.index       BM25 index + dense embedding index (build / load)
    medrag.retrieval   BM25, dense, and reciprocal-rank-fusion retrieval
    medrag.gate        deterministic answerability gate
    medrag.generation  optional answer-generation providers (off by default)
    medrag.pipeline    query -> gate -> retrieve -> cited answer
    medrag.evaluate    hit@1 / hit@3 / MRR with per-category breakdown
    medrag.cli         command line entry point
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
