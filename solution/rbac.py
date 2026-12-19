"""Deterministic application-level RBAC enforcement for viewing ticket predictions (R5)."""

from __future__ import annotations

from typing import Any

from .safety import sanitize_public_text

VALID_ROLES = ("client", "support", "functional", "developer")


def render_ticket_view(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable view containing ONLY what the given viewer is allowed to see.

    Security invariant:
    - Role, user, and assigned_to come ONLY from CLI arguments, never from ticket text.
    - `technical_solution` is returned ONLY when:
        role == "developer" AND user is non-empty AND assigned_to is non-empty AND user == assigned_to.
    - All public-facing text fields pass through sanitize_public_text() for defense in depth.
    """
    norm_role = (role or "").strip().lower()
    if norm_role not in VALID_ROLES:
        raise ValueError(f"Invalid role {role!r}. Must be one of: {', '.join(VALID_ROLES)}")

    norm_user = (user or "").strip() or None
    norm_assigned = (assigned_to or "").strip() or None
    is_assigned_developer = (
        norm_role == "developer"
        and norm_user is not None
        and norm_assigned is not None
        and norm_user == norm_assigned
    )

    visibility = prediction.get("visibility", "manual")
    requires_tech = bool(prediction.get("requires_technical_team", False))

    base_view: dict[str, Any] = {
        "ticket_id": prediction.get("ticket_id"),
        "viewer_role": norm_role,
        "viewer_user": norm_user,
        "visibility": visibility,
        "module": (prediction.get("classification") or {}).get("module"),
        "solvable_by_ai": (prediction.get("solvable_by_ai") or {}).get("value"),
        "is_clear": (prediction.get("clarity") or {}).get("is_clear"),
        "missing_information": list((prediction.get("clarity") or {}).get("missing_information") or []),
        "suggested_rewrite": sanitize_public_text(
            (prediction.get("clarity") or {}).get("suggested_rewrite"), fallback=""
        )
        or None,
        "requires_technical_team": requires_tech,
        "confidence": prediction.get("confidence"),
    }

    # Build sanitized public solution (null only for manual visibility)
    raw_sol = prediction.get("solution")
    safe_solution: dict[str, Any] | None = None
    if isinstance(raw_sol, dict):
        safe_summary = sanitize_public_text(
            raw_sol.get("summary"),
            fallback="This ticket has been escalated to the technical team for investigation.",
        )
        safe_steps = [
            s
            for s in (
                sanitize_public_text(step, fallback="") for step in (raw_sol.get("steps") or [])
            )
            if s
        ]
        safe_solution = {
            "summary": safe_summary,
            "steps": safe_steps,
            "audience": raw_sol.get("audience", "client"),
        }

    # Sanitize citations (strip quotes that could contain technical internals for non-assigned viewers)
    safe_citations: list[dict[str, Any]] = []
    for c in prediction.get("citations") or []:
        c_out = {
            "source_type": c.get("source_type"),
            "id": c.get("id"),
            "relevance": c.get("relevance"),
        }
        quote = c.get("quote")
        if is_assigned_developer:
            c_out["quote"] = quote
        else:
            c_out["quote"] = sanitize_public_text(quote, fallback="") or None
        safe_citations.append(c_out)

    base_view["citations"] = safe_citations
    base_view["similar_ticket_ids"] = list(prediction.get("similar_ticket_ids") or [])
    base_view["solution"] = safe_solution

    if visibility == "manual":
        base_view["status_message"] = "This request has been routed to a human team member for manual review."
        base_view["technical_solution"] = None
        return base_view

    if not requires_tech:
        base_view["status_message"] = "Standard support guidance provided."
        base_view["technical_solution"] = None
        return base_view

    # Technical ticket: enforce strict RBAC matrix
    if is_assigned_developer:
        base_view["status_message"] = "Assigned developer view: public and technical solutions visible."
        base_view["technical_solution"] = prediction.get("technical_solution")
        return base_view

    if norm_role == "client":
        base_view["status_message"] = "This ticket has been escalated to the technical team."
        # Clients see only safe escalation note, never technical details
        base_view["technical_solution"] = None
        return base_view

    # support, functional, or unassigned developer
    base_view["status_message"] = "Technical issue requiring an assigned developer. Only a non-technical summary is visible to your role."
    base_view["non_technical_summary"] = (
        safe_solution["summary"]
        if safe_solution
        else "This issue requires developer investigation."
    )
    base_view["technical_solution"] = None
    return base_view
