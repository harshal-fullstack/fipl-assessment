"""Optional MCP server exposing KB search, graph lookup, ticket analysis, and RBAC view tools.

Requires the optional `mcp` Python package (`pip install mcp`).
Run with: python -m solution mcp
"""

from __future__ import annotations

import json

from .config import get_settings
from .graph import lookup_error_codes
from .pipeline import TicketAssistant
from .rbac import render_ticket_view


def run_mcp_server() -> None:
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The optional `mcp` package is not installed. Install it with: pip install mcp"
        ) from exc

    settings = get_settings()
    assistant = TicketAssistant(settings)
    mcp = FastMCP("erp-support-ticket-assistant")

    @mcp.tool()
    def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """Search past tickets and module notes using hybrid BM25 + TF-IDF + graph retrieval."""
        res = assistant.retriever.search(
            subject=query,
            description="",
            top_k_tickets=top_k,
            top_k_module_chunks=top_k,
        )
        out = [
            {
                "id": h.doc.doc_id,
                "chunk_id": h.doc.chunk_id,
                "source_type": h.doc.source_type,
                "module": h.doc.module,
                "title": h.doc.title,
                "score": h.score,
                "summary": h.doc.public_text[:280],
            }
            for h in res.all_hits[:top_k]
        ]
        return json.dumps(out, indent=2, ensure_ascii=False)

    @mcp.tool()
    def lookup_error_code_graph(error_code: str) -> str:
        """Look up linked past tickets and graph paths for an ERP error code."""
        hits, known, unknown = lookup_error_codes(assistant.retriever.conn, [error_code])
        return json.dumps(
            {
                "error_code": error_code.upper(),
                "known": sorted(known),
                "unknown": sorted(unknown),
                "paths": [h.path for h in hits],
                "ticket_ids": [h.ticket_id for h in hits],
            },
            indent=2,
            ensure_ascii=False,
        )

    @mcp.tool()
    def analyze_ticket(
        ticket_id: str,
        subject: str,
        description: str,
        module: str | None = None,
        attachments_text: str | None = None,
        role: str = "client",
        user: str | None = None,
        assigned_to: str | None = None,
    ) -> str:
        """Analyze one ERP support ticket and return the RBAC-filtered view for the caller."""
        ticket = {
            "ticket_id": ticket_id,
            "created_at": "2026-01-01T00:00:00Z",
            "client_id": "C-000",
            "priority": "P3",
            "module": module,
            "subject": subject,
            "description": description,
            "attachments_text": attachments_text,
        }
        pred = assistant.analyze_ticket(ticket)
        view = render_ticket_view(pred, role=role, user=user, assigned_to=assigned_to)
        return json.dumps(view, indent=2, ensure_ascii=False)

    mcp.run()
