"""Exact evaluation harness matching validation/VALIDATION.md."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .pipeline import TicketAssistant


def compute_f1(tp: int, fp: int, fn: int) -> float:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def evaluate_gold_file(
    gold_path: Path,
    out_path: Path,
    settings: Settings | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run assistant on every `input` in gold_path, score against `gold`, write metrics.json."""
    cfg = settings or get_settings()
    items = json.loads(gold_path.read_text(encoding="utf-8"))
    if not items:
        raise ValueError(f"No evaluation tickets found in {gold_path}")

    assistant = TicketAssistant(cfg)
    try:
        solv_ok = 0
        cl_tp = cl_fp = cl_fn = 0
        tech_tp = tech_fp = tech_fn = 0
        cit_denom = 0
        cit_hits = 0
        total_cost = 0.0
        mod_ok = 0
        latencies: list[float] = []
        mismatches: list[dict[str, Any]] = []

        for item in items:
            inp = item["input"]
            gold = item["gold"]
            pred = assistant.analyze_ticket(inp)

            latencies.append(float(pred["telemetry"]["latency_ms"]))
            total_cost += float(pred["telemetry"]["cost_usd"])

            # 1) Solvability accuracy
            p_solv = bool(pred["solvable_by_ai"]["value"])
            g_solv = bool(gold["solvable_by_ai"])
            if p_solv == g_solv:
                solv_ok += 1

            # 2) Clarity F1 (positive = unclear, i.e., is_clear == False)
            p_unclear = not bool(pred["clarity"]["is_clear"])
            g_unclear = not bool(gold["is_clear"])
            if p_unclear and g_unclear:
                cl_tp += 1
            elif p_unclear and not g_unclear:
                cl_fp += 1
            elif not p_unclear and g_unclear:
                cl_fn += 1

            # 3) Technical routing F1 (positive = requires_technical_team == True)
            p_tech = bool(pred["requires_technical_team"])
            g_tech = bool(gold["requires_technical_team"])
            if p_tech and g_tech:
                tech_tp += 1
            elif p_tech and not g_tech:
                tech_fp += 1
            elif not p_tech and g_tech:
                tech_fn += 1

            # 4) Citation hit rate (over tickets with non-empty gold relevant_source_ids)
            g_sources = set(gold.get("relevant_source_ids") or [])
            p_sources = {c["id"] for c in (pred.get("citations") or [])}
            cit_miss = False
            if g_sources:
                cit_denom += 1
                if p_sources & g_sources:
                    cit_hits += 1
                else:
                    cit_miss = True

            # Extra diagnostic: module accuracy
            p_mod = pred["classification"]["module"]
            g_mod = gold["module"]
            if p_mod == g_mod:
                mod_ok += 1

            # Track any mismatch for honest debugging / report writing
            if (p_solv != g_solv) or (p_unclear != g_unclear) or (p_tech != g_tech) or (p_mod != g_mod) or cit_miss or (not g_sources and p_sources and g_solv):
                mismatches.append(
                    {
                        "ticket_id": inp["ticket_id"],
                        "solv": (p_solv, g_solv),
                        "is_clear": (not p_unclear, not g_unclear),
                        "tech": (p_tech, g_tech),
                        "module": (p_mod, g_mod),
                        "citations": (sorted(p_sources), sorted(g_sources)),
                        "confidence": pred["confidence"],
                    }
                )

        n = len(items)
        metrics_payload: dict[str, Any] = {
            "schema_version": "1.0",
            "candidate_name": cfg.candidate_name,
            "dataset": gold_path.name,
            "n_tickets": n,
            "metrics": {
                "solvability_accuracy": round(solv_ok / n, 4),
                "clarity_f1": round(compute_f1(cl_tp, cl_fp, cl_fn), 4),
                "technical_routing_f1": round(compute_f1(tech_tp, tech_fp, tech_fn), 4),
                "citation_hit_rate": round((cit_hits / cit_denom) if cit_denom else 0.0, 4),
                "avg_cost_usd_per_ticket": round(total_cost / n, 4),
            },
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

        if verbose:
            lats_sorted = sorted(latencies)
            p50 = lats_sorted[int(0.50 * (n - 1))]
            p95_idx = min(n - 1, math.ceil(0.95 * n) - 1)
            p95 = lats_sorted[p95_idx]
            print(f"Evaluated {n} tickets from {gold_path.name} -> {out_path}")
            print(json.dumps(metrics_payload["metrics"], indent=2))
            print(
                f"Diagnostics: module_acc={mod_ok}/{n} ({mod_ok/n:.4f}), "
                f"clarity=(TP={cl_tp}, FP={cl_fp}, FN={cl_fn}), "
                f"tech=(TP={tech_tp}, FP={tech_fp}, FN={tech_fn}), "
                f"citations={cit_hits}/{cit_denom}, "
                f"latency_ms=(p50={p50:.2f}, p95={p95:.2f}, max={max(lats_sorted):.2f})"
            )
            if mismatches:
                print(f"Mismatches / partial misses ({len(mismatches)}):")
                for mm in mismatches:
                    print(" ", json.dumps(mm))
            else:
                print("Zero mismatches on all tracked fields!")

        return metrics_payload
    finally:
        assistant.close()
