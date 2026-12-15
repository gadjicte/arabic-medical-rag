"""End to end: question -> answerability gate -> retrieval -> cited answer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .arabic import tokenize
from .config import AppConfig
from .embeddings import EmbeddingBackend
from .gate import AnswerabilityGate, GateDecision, compute_signals
from .generation import (
    AnswerGenerator,
    GenerationError,
    Passage,
    RetrievalOnlyGenerator,
    build_generator,
)
from .index import SearchIndex, load_index
from .retrieval import HybridRetriever


@dataclass(frozen=True)
class Citation:
    rank: int
    doc_id: str
    category: str
    score: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "doc_id": self.doc_id,
            "category": self.category,
            "score": round(self.score, 6),
            "text": self.text,
        }


@dataclass
class Answer:
    query: str
    answerable: bool
    reason: str
    citations: list[Citation]
    text: str
    generator: str
    gate: GateDecision
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answerable": self.answerable,
            "reason": self.reason,
            "generator": self.generator,
            "text": self.text,
            "citations": [c.to_dict() for c in self.citations],
            "gate": self.gate.to_dict(),
            "notes": self.notes,
        }

    def format_text(self) -> str:
        lines = [f"question: {self.query}"]
        lines.append(f"answerable: {'yes' if self.answerable else 'no'} ({self.reason})")
        if self.notes:
            lines.extend(f"note: {note}" for note in self.notes)
        if self.text:
            lines.append("")
            lines.append(self.text)
        if self.citations:
            lines.append("")
            lines.append("sources:" if self.answerable else "nearest document (not returned as an answer):")
            for citation in self.citations:
                lines.append(
                    f"  [{citation.rank}] {citation.doc_id} | {citation.category} | score={citation.score:.4f}"
                )
                lines.append(f"      {citation.text}")
        return "\n".join(lines)


class RAGPipeline:
    def __init__(
        self,
        index: SearchIndex,
        cfg: AppConfig,
        *,
        gate: AnswerabilityGate | None = None,
        generator: AnswerGenerator | None = None,
        backend: EmbeddingBackend | None = None,
    ):
        self.index = index
        self.cfg = cfg
        self.gate = gate or AnswerabilityGate(cfg.gate)
        self.generator = generator or RetrievalOnlyGenerator()
        self.retriever = HybridRetriever(index, cfg, fusion="rrf", backend=backend)

    @classmethod
    def from_config(
        cls, cfg: AppConfig, *, generator: AnswerGenerator | None = None, log=print
    ) -> "RAGPipeline":
        return cls(load_index(cfg, log=log), cfg, generator=generator)

    def ask(self, query: str, k: int = 3) -> Answer:
        bm25_scores = self.retriever.bm25.scores(query)
        dense_scores = self.retriever.dense.scores(query)
        signals = compute_signals(bm25_scores, dense_scores, len(tokenize(query, self.cfg.text)))
        decision = self.gate.decide(signals)

        fused = self.retriever.fuse(bm25_scores, dense_scores)
        hits = sorted(
            range(len(fused)), key=lambda i: -fused[i]
        )[: max(1, k)]
        citations = [
            Citation(
                rank=rank + 1,
                doc_id=self.index.corpus.doc_ids[doc_idx],
                category=self.index.corpus.categories[doc_idx],
                score=float(fused[doc_idx]),
                text=self.index.corpus.texts[doc_idx],
            )
            for rank, doc_idx in enumerate(hits)
        ]

        if not decision.answerable:
            text = (
                "No answer: the best match in the corpus is below the answerability "
                f"threshold ({decision.reason}: dense_top1={signals.dense_top1:.3f} "
                f"vs {self.cfg.gate.min_dense_similarity:.2f}, "
                f"lexical_per_token={signals.lexical_top1_per_token:.2f} "
                f"vs {self.cfg.gate.min_lexical_score_per_token:.2f})."
            )
            return Answer(
                query=query,
                answerable=False,
                reason=decision.reason,
                citations=citations[:1],
                text=text,
                generator=self.generator.name,
                gate=decision,
            )

        notes: list[str] = []
        generated = ""
        if not isinstance(self.generator, RetrievalOnlyGenerator):
            passages = [
                Passage(rank=c.rank, doc_id=c.doc_id, category=c.category, text=c.text)
                for c in citations[: self.cfg.generation.max_context_docs]
            ]
            try:
                generated = self.generator.generate(query, passages)
            except GenerationError as exc:
                notes.append(f"generation failed, returning retrieved documents only: {exc}")

        if not generated:
            body = [
                f"[{c.rank}] ({c.category}) {c.text}" for c in citations
            ]
            generated = (
                "retrieval-only mode: no generation model is configured, "
                "so the retrieved consultations are returned as the answer context.\n"
                + "\n".join(body)
            )
        return Answer(
            query=query,
            answerable=True,
            reason=decision.reason,
            citations=citations,
            text=generated,
            generator=self.generator.name,
            gate=decision,
            notes=notes,
        )


def build_pipeline(cfg: AppConfig, *, log=print) -> RAGPipeline:
    generator = build_generator(cfg.generation)
    return RAGPipeline.from_config(cfg, generator=generator, log=log)
