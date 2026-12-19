"""CLI entry point for the AI Support Ticket Assistant.

Supported commands (matching docs/BUILD.md):
    python -m solution index --tickets data/tickets/past_tickets.json
    python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
    python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
    python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
    python -m solution mcp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings
from .evaluator import evaluate_gold_file
from .pipeline import predict_jsonl
from .rbac import VALID_ROLES, render_ticket_view
from .retrieval import build_index


def cmd_index(args: argparse.Namespace) -> int:
    settings = get_settings()
    tickets_path = Path(args.tickets)
    modules_dir = Path(args.modules) if args.modules else settings.modules_dir
    meta = build_index(tickets_path=tickets_path, modules_dir=modules_dir, db_path=settings.index_db_path)
    print(f"Index built at {settings.index_db_path}")
    print(json.dumps(meta, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    settings = get_settings()
    if not settings.index_db_path.exists():
        build_index(settings.kb_tickets_path, settings.modules_dir, settings.index_db_path)
    n = predict_jsonl(Path(args.input), Path(args.output), settings=settings)
    print(f"Wrote {n} prediction(s) to {args.output}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    settings = get_settings()
    if not settings.index_db_path.exists():
        build_index(settings.kb_tickets_path, settings.modules_dir, settings.index_db_path)
    evaluate_gold_file(Path(args.gold), Path(args.out), settings=settings, verbose=True)
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    preds_path = Path(args.predictions)
    if not preds_path.exists():
        print(f"Error: predictions file not found: {preds_path}", file=sys.stderr)
        return 1

    target: dict | None = None
    with preds_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("ticket_id") == args.ticket_id:
                target = obj
                break

    if target is None:
        print(f"Error: ticket_id '{args.ticket_id}' not found in {preds_path}", file=sys.stderr)
        return 1

    view = render_ticket_view(
        prediction=target,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to,
    )
    print(json.dumps(view, indent=2, ensure_ascii=False))
    return 0


def cmd_mcp(_args: argparse.Namespace) -> int:
    from .mcp_server import run_mcp_server

    run_mcp_server()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m solution", description="AI Support Ticket Assistant CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build or rebuild the local SQLite KB + graph index.")
    p_idx.add_argument("--tickets", required=True, help="Path to past_tickets.json knowledge base.")
    p_idx.add_argument("--modules", default=None, help="Optional path to module notes directory.")
    p_idx.set_defaults(func=cmd_index)

    p_pred = sub.add_parser("predict", help="Run predictions on a JSONL file of tickets.")
    p_pred.add_argument("--input", required=True, help="Input JSONL matching ticket_input.schema.json.")
    p_pred.add_argument("--output", required=True, help="Output JSONL matching prediction.schema.json.")
    p_pred.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Evaluate predictions against a gold JSON file.")
    p_eval.add_argument("--gold", required=True, help="Path to gold dataset (e.g. practice_tickets.json).")
    p_eval.add_argument("--out", required=True, help="Output path for metrics.json.")
    p_eval.set_defaults(func=cmd_evaluate)

    p_view = sub.add_parser("view", help="View one ticket filtered strictly by viewer role (RBAC).")
    p_view.add_argument("--predictions", required=True, help="Path to predictions JSONL.")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to display.")
    p_view.add_argument("--role", required=True, choices=VALID_ROLES, help="Viewer role.")
    p_view.add_argument("--user", default=None, help="Viewer user ID (developers only).")
    p_view.add_argument("--assigned-to", default=None, help="Developer assigned to the ticket.")
    p_view.set_defaults(func=cmd_view)

    p_mcp = sub.add_parser("mcp", help="Run optional MCP stdio server.")
    p_mcp.set_defaults(func=cmd_mcp)

    return ap


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
