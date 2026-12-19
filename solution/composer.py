"""Builds grounded citations, safe public solution, and restricted technical_solution."""

from __future__ import annotations

import re
from typing import Any

from .classifier import DecisionBundle, compute_confidence
from .retrieval import RetrievalHit, RetrievalResult
from .safety import sanitize_public_text


def _select_citations(
    decisions: DecisionBundle,
    retrieval: RetrievalResult,
    valid_source_ids: set[str],
    min_score: float,
) -> tuple[list[dict[str, Any]], list[str], float]:
    """Select grounded KB citations (tickets + module notes) strictly verified against KB IDs."""
    if not decisions.solvable_by_ai:
        return [], [], 0.0

    # If query carries a specific error code NOT in the KB at all, do NOT cite unrelated sources
    if retrieval.unknown_error_codes and not retrieval.known_error_codes:
        return [], [], 0.0

    selected_hits: list[RetrievalHit] = []
    seen_doc_ids: set[str] = set()
    primary_mod = decisions.module

    # Best ticket hit(s): require strong lexical similarity (word/char TF-IDF) unless exact error code match
    best_ticket_score = retrieval.ticket_hits[0].score if retrieval.ticket_hits else 0.0
    for h in retrieval.ticket_hits[:3]:
        if h.doc.is_non_support:
            continue
        same_mod = h.doc.module == primary_mod
        if h.exact_error_match:
            ok = h.score >= min_score
        else:
            # Strict evidence gate to avoid false citations from incidental word overlap (e.g. "cancelled", "total")
            tf_ok = h.word_tfidf >= 0.24 or (h.word_tfidf >= 0.18 and h.char_tfidf >= 0.22)
            ok = same_mod and tf_ok and h.score >= max(min_score + 0.12, 0.38)
            if not same_mod and h.score >= 0.58 and h.word_tfidf >= 0.34:
                ok = True
        if ok and h.doc.doc_id in valid_source_ids and h.doc.doc_id not in seen_doc_ids:
            if selected_hits and not h.exact_error_match and h.score < best_ticket_score * 0.72:
                continue
            selected_hits.append(h)
            seen_doc_ids.add(h.doc.doc_id)

    # Best module note bullet(s) — evaluate separately so compound/multi-issue tickets cite both!
    best_mod_score = retrieval.module_hits[0].score if retrieval.module_hits else 0.0
    for h in retrieval.module_hits[:3]:
        is_bullet = "#bullet-" in h.doc.chunk_id
        same_mod = h.doc.module == primary_mod
        tf_ok = h.word_tfidf >= 0.26 if is_bullet else h.word_tfidf >= 0.34
        threshold = 0.36 if is_bullet else 0.46
        if (
            same_mod
            and tf_ok
            and h.score >= threshold
            and h.doc.doc_id in valid_source_ids
            and h.doc.doc_id not in seen_doc_ids
        ):
            if h.score < max(best_mod_score * 0.72, threshold):
                continue
            selected_hits.append(h)
            seen_doc_ids.add(h.doc.doc_id)

    selected_hits.sort(key=lambda h: (-h.score, h.doc.doc_id))

    citations: list[dict[str, Any]] = []
    similar_ticket_ids: list[str] = []
    top_score = 0.0

    for h in selected_hits[:4]:
        top_score = max(top_score, h.score)
        raw_quote = h.doc.public_text[:280].strip() if h.doc.public_text else None
        # For developer tickets, make sure even the citation quote has zero technical details
        safe_quote = sanitize_public_text(raw_quote, fallback="") if raw_quote else None
        if h.doc.source_type == "ticket":
            similar_ticket_ids.append(h.doc.doc_id)
        citations.append(
            {
                "source_type": h.doc.source_type,
                "id": h.doc.doc_id,
                "relevance": round(float(h.score), 2),
                "quote": (safe_quote[:280] if safe_quote else None),
            }
        )

    return citations, similar_ticket_ids, top_score


def _dedupe_steps(steps: list[str], limit: int = 6) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for s in steps:
        clean = re.sub(r"\s+", " ", s.strip()).rstrip(".")
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(clean + ".")
        if len(out) >= limit:
            break
    return out


def compose_prediction_content(
    decisions: DecisionBundle,
    retrieval: RetrievalResult,
    valid_source_ids: set[str],
    min_citation_score: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]], list[str], float]:
    """Build (solution, technical_solution, citations, similar_ticket_ids, confidence)."""
    citations, similar_ids, top_score = _select_citations(
        decisions, retrieval, valid_source_ids, min_citation_score
    )
    confidence = compute_confidence(
        decisions.solvable_by_ai,
        decisions.is_clear,
        len(citations),
        top_score,
        retrieval,
    )

    # 1) Manual / out-of-scope ticket (solution MUST be null per schema)
    if decisions.visibility == "manual":
        return None, None, [], [], confidence

    cited_ids = {c["id"] for c in citations}
    cited_tickets = [h for h in retrieval.ticket_hits if h.doc.doc_id in cited_ids]
    cited_notes = [h for h in retrieval.module_hits if h.doc.doc_id in cited_ids]

    # 2) Technical / developer-restricted ticket
    if decisions.requires_technical_team:
        dev_ticket = next(
            (h for h in cited_tickets if h.doc.resolved_by_role == "developer"),
            None,
        ) or next(
            (h for h in retrieval.ticket_hits if h.doc.resolved_by_role == "developer" and h.score >= 0.30),
            None,
        )

        # Public-safe summary & steps (NEVER include dev fixes here!)
        public_parts: list[str] = [
            "This issue has been escalated to the technical team for investigation."
        ]
        public_steps: list[str] = []

        if not decisions.is_clear and decisions.missing_information:
            public_steps.append(
                f"Please share the following details to help the technical team investigate: {', '.join(decisions.missing_information)}."
            )

        # If the ticket also matched a non-technical issue (e.g., module note or support ticket), surface safe guidance
        for nh in cited_notes[:2]:
            if "#bullet-" in nh.doc.chunk_id:
                safe_note = sanitize_public_text(nh.doc.public_text, fallback="")
                if safe_note:
                    public_parts.append(f"For the non-technical request: {safe_note}")
                    for st in nh.doc.resolution_steps[:2]:
                        safe_st = sanitize_public_text(st, fallback="")
                        if safe_st:
                            public_steps.append(safe_st)

        for th in cited_tickets:
            if th.doc.resolved_by_role != "developer":
                safe_pub = sanitize_public_text(th.doc.public_text, fallback="")
                if safe_pub:
                    public_parts.append(safe_pub)
                for st in th.doc.resolution_steps[:2]:
                    safe_st = sanitize_public_text(st, fallback="")
                    if safe_st:
                        public_steps.append(safe_st)

        if not public_steps:
            public_steps.append(
                "Avoid repeating the failing action until the technical team confirms the fix."
            )
        else:
            public_steps.append(
                "Wait for technical team confirmation before re-running the affected technical job or document."
            )

        safe_summary = sanitize_public_text(
            " ".join(public_parts),
            fallback="This issue has been escalated to the technical team for investigation.",
        )
        safe_steps = [
            sanitize_public_text(s, fallback="")
            for s in _dedupe_steps(public_steps, limit=5)
        ]
        safe_steps = [s for s in safe_steps if s]

        solution: dict[str, Any] = {
            "summary": safe_summary,
            "steps": safe_steps,
            "audience": "client",
        }

        # Developer-only technical_solution (strictly redacted from non-assigned viewers by rbac.py)
        if dev_ticket is not None:
            affected = sorted(set(dev_ticket.doc.services + dev_ticket.doc.internal_objects + dev_ticket.doc.hotfixes))
            fix_steps = list(dev_ticket.doc.resolution_steps) or [dev_ticket.doc.technical_text]
            tech_sol: dict[str, Any] = {
                "root_cause_hypothesis": dev_ticket.doc.root_cause
                or f"Suspected technical issue matching {dev_ticket.doc.doc_id}.",
                "fix_steps": _dedupe_steps(fix_steps, limit=6),
                "affected_components": affected or [f"{decisions.module} backend service"],
            }
        else:
            tech_sol = {
                "root_cause_hypothesis": "Suspected software defect or backend service issue requiring developer triage (no exact past ticket match).",
                "fix_steps": [
                    "Collect server/application logs and exact software version.",
                    "Reproduce the issue in a non-production environment before applying any data repair.",
                ],
                "affected_components": [f"{decisions.module} module"],
            }

        return solution, tech_sol, citations, similar_ids, confidence

    # 3) Direct (support/functional) ticket with NO KB match -> honest uncertainty!
    if not citations:
        err_note = (
            f" ({', '.join(retrieval.unknown_error_codes)})"
            if retrieval.unknown_error_codes
            else ""
        )
        summary = (
            f"No documented solution was found in the knowledge base for this {decisions.module} issue{err_note}. "
            "Escalating to functional/support staff for investigation without guessing a fix."
        )
        steps = [
            "Collect the exact document reference, filters/settings used, and dated screenshots.",
            "Route to functional support to verify the business records and determine the root cause.",
            "Do not make unapproved manual adjustments or duplicate postings until reviewed.",
        ]
        if decisions.missing_information:
            steps.insert(0, f"Request missing details: {', '.join(decisions.missing_information)}.")
        return (
            {
                "summary": summary,
                "steps": _dedupe_steps(steps, limit=5),
                "audience": "support",
            },
            None,
            [],
            [],
            confidence,
        )

    # 4) Direct ticket WITH grounded KB evidence
    summaries: list[str] = []
    all_steps: list[str] = []

    if not decisions.is_clear and decisions.missing_information:
        summaries.append(
            f"More information is needed before confirming the fix ({', '.join(decisions.missing_information)})."
        )
        all_steps.append(
            f"Ask the requester for: {', '.join(decisions.missing_information)}."
        )

    audience = "client"
    for h in cited_tickets[:2]:
        pub = sanitize_public_text(h.doc.public_text, fallback="")
        if pub:
            prefix = "If confirmed, " if not decisions.is_clear else ""
            summaries.append(prefix + pub)
        if h.doc.resolved_by_role == "functional":
            audience = "functional"
        for st in h.doc.resolution_steps[:3]:
            safe_st = sanitize_public_text(st, fallback="")
            if safe_st:
                all_steps.append(safe_st)

    for nh in cited_notes[:2]:
        pub = sanitize_public_text(nh.doc.public_text, fallback="")
        if pub:
            summaries.append(pub)
        for st in nh.doc.resolution_steps[:3]:
            safe_st = sanitize_public_text(st, fallback="")
            if safe_st:
                all_steps.append(safe_st)

    final_summary = sanitize_public_text(
        " ".join(summaries),
        fallback="Review the cited knowledge-base sources with support.",
    )
    final_steps = [
        sanitize_public_text(s, fallback="") for s in _dedupe_steps(all_steps, limit=6)
    ]
    final_steps = [s for s in final_steps if s] or ["Verify details with functional support using the cited sources."]

    return (
        {
            "summary": final_summary,
            "steps": final_steps,
            "audience": audience,
        },
        None,
        citations,
        similar_ids,
        confidence,
    )
