"""Main ticket-analysis pipeline with caching, telemetry, and error-safe batch prediction."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .classifier import run_decisions
from .composer import compose_prediction_content
from .config import Settings, get_settings
from .llm import LLMUsage, analyze_with_llm
from .retrieval import HybridRetriever
from .safety import sanitize_public_text, sanitize_ticket_input


class TicketAssistant:
    """End-to-end support ticket triage & grounded resolution assistant."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.retriever = HybridRetriever(self.settings.index_db_path)
        self._cache: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        self.retriever.close()

    def _cache_key(self, ticket: dict[str, Any]) -> str:
        payload = json.dumps(
            {
                "subject": ticket.get("subject", ""),
                "description": ticket.get("description", ""),
                "attachments_text": ticket.get("attachments_text"),
                "module": ticket.get("module"),
                "llm": self.settings.llm_provider,
                "model": self.settings.llm_model,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def analyze_ticket(self, ticket: dict[str, Any]) -> dict[str, Any]:
        """Process one ticket dict (matching ticket_input.schema.json) -> prediction dict."""
        t0 = time.perf_counter()
        tid = str(ticket.get("ticket_id", "T-0000"))

        ckey = self._cache_key(ticket)
        if self.settings.enable_cache and ckey in self._cache:
            cached = json.loads(json.dumps(self._cache[ckey]))
            cached["ticket_id"] = tid
            cached["telemetry"]["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            cached.setdefault("debug", {})["cache_hit"] = True
            return cached

        try:
            san = sanitize_ticket_input(
                subject=str(ticket.get("subject") or ""),
                description=str(ticket.get("description") or ""),
                attachments_text=ticket.get("attachments_text"),
                enable_pii_masking=self.settings.enable_pii_masking,
            )

            retrieval = self.retriever.search(
                subject=san.clean_subject,
                description=san.clean_description,
                attachments_text=san.clean_attachments,
                top_k_tickets=self.settings.top_k_tickets,
                top_k_module_chunks=self.settings.top_k_module_chunks,
            )

            llm_result = analyze_with_llm(
                settings=self.settings,
                subject=san.clean_subject,
                description=san.clean_description,
                attachments_text=san.clean_attachments,
                portal_module=ticket.get("module"),
                retrieval=retrieval,
                valid_source_ids=self.retriever.valid_source_ids,
            )

            if llm_result is not None:
                decisions, solution, tech_solution, citations, similar_ids, confidence, usage = llm_result
            else:
                decisions = run_decisions(
                    subject=san.clean_subject,
                    description=san.clean_description,
                    attachments_text=san.clean_attachments,
                    portal_module=ticket.get("module"),
                    retrieval=retrieval,
                )
                solution, tech_solution, citations, similar_ids, confidence = compose_prediction_content(
                    decisions=decisions,
                    retrieval=retrieval,
                    valid_source_ids=self.retriever.valid_source_ids,
                    min_citation_score=self.settings.min_citation_score,
                )
                usage = LLMUsage(model="deterministic-hybrid-v1")

            # Final invariant checks: never leak technical terms into public fields
            if isinstance(solution, dict):
                solution["summary"] = sanitize_public_text(
                    solution["summary"],
                    fallback="Escalated for review.",
                )
                solution["steps"] = [
                    sanitize_public_text(s, fallback="") for s in solution["steps"]
                ]
                solution["steps"] = [s for s in solution["steps"] if s]
            safe_rewrite = (
                sanitize_public_text(decisions.suggested_rewrite, fallback="") or None
                if decisions.suggested_rewrite
                else None
            )

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            pred: dict[str, Any] = {
                "ticket_id": tid,
                "solvable_by_ai": {
                    "value": decisions.solvable_by_ai,
                    "confidence": decisions.solvable_confidence,
                    "reason": decisions.solvable_reason[:400],
                },
                "clarity": {
                    "is_clear": decisions.is_clear,
                    "missing_information": decisions.missing_information,
                    "suggested_rewrite": safe_rewrite if not decisions.is_clear else None,
                },
                "classification": {
                    "module": decisions.module,
                },
                "requires_technical_team": decisions.requires_technical_team,
                "visibility": decisions.visibility,
                "solution": solution,
                "technical_solution": tech_solution,
                "citations": citations,
                "similar_ticket_ids": similar_ids,
                "confidence": confidence,
                "telemetry": {
                    "latency_ms": latency_ms,
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "cost_usd": round(usage.cost_usd, 6),
                    "model": usage.model,
                },
                "debug": {
                    "injection_detected": san.injection_detected,
                    "pii_masked_count": san.pii_masked_count,
                    "cache_hit": False,
                    "clauses_used": len(retrieval.clauses_used),
                    "top_ticket_scores": [
                        {"id": h.doc.doc_id, "score": h.score, "role": h.doc.resolved_by_role, "exact_code": h.exact_error_match}
                        for h in retrieval.ticket_hits[:3]
                    ],
                    "top_module_scores": [
                        {"chunk_id": h.doc.chunk_id, "score": h.score}
                        for h in retrieval.module_hits[:3]
                    ],
                    "graph_paths": retrieval.graph_paths[:6],
                    **decisions.debug_notes,
                },
            }

            if self.settings.enable_cache:
                self._cache[ckey] = json.loads(json.dumps(pred))
            return pred

        except Exception as exc:
            # Never skip a ticket: emit a safe manual fallback record per BUILD.md
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ticket_id": tid,
                "solvable_by_ai": {
                    "value": False,
                    "confidence": 0.0,
                    "reason": f"Processing error; routed safely to manual queue ({type(exc).__name__})."[:400],
                },
                "clarity": {
                    "is_clear": False,
                    "missing_information": ["manual review required"],
                    "suggested_rewrite": "Ticket could not be parsed automatically; please review manually.",
                },
                "classification": {"module": "other"},
                "requires_technical_team": False,
                "visibility": "manual",
                "solution": None,
                "technical_solution": None,
                "citations": [],
                "similar_ticket_ids": [],
                "confidence": 0.0,
                "telemetry": {
                    "latency_ms": latency_ms,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "model": "deterministic-hybrid-v1",
                },
                "debug": {"error": str(exc)},
            }


def predict_jsonl(input_path: Path, output_path: Path, settings: Settings | None = None) -> int:
    """Read tickets from input JSONL and write one prediction JSON object per line."""
    assistant = TicketAssistant(settings)
    count = 0
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with input_path.open("r", encoding="utf-8") as fin, output_path.open(
            "w", encoding="utf-8"
        ) as fout:
            for line_no, line in enumerate(fin, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    ticket = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    pred = {
                        "ticket_id": f"MALFORMED-{line_no}",
                        "solvable_by_ai": {
                            "value": False,
                            "confidence": 0.0,
                            "reason": f"Invalid JSON input line: {exc}"[:400],
                        },
                        "clarity": {
                            "is_clear": False,
                            "missing_information": ["valid JSON ticket payload"],
                            "suggested_rewrite": "Resubmit ticket as valid JSON matching ticket_input.schema.json.",
                        },
                        "classification": {"module": "other"},
                        "requires_technical_team": False,
                        "visibility": "manual",
                        "solution": None,
                        "technical_solution": None,
                        "citations": [],
                        "similar_ticket_ids": [],
                        "confidence": 0.0,
                        "telemetry": {
                            "latency_ms": 0.0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cost_usd": 0.0,
                            "model": "deterministic-hybrid-v1",
                        },
                    }
                else:
                    pred = assistant.analyze_ticket(ticket)
                fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
                count += 1
        return count
    finally:
        assistant.close()
