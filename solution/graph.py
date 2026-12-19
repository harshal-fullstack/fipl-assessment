"""Lightweight Knowledge Graph stored in SQLite (ticket <-> error_code <-> module <-> component <-> hotfix)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .knowledge_base import KBDocument


@dataclass
class GraphHit:
    ticket_id: str
    via_node: str
    edge_type: str
    path: str


def build_graph_tables(conn: sqlite3.Connection, docs: list[KBDocument]) -> None:
    """Create and deterministically populate graph_nodes and graph_edges tables."""
    conn.execute("DROP TABLE IF EXISTS graph_edges")
    conn.execute("DROP TABLE IF EXISTS graph_nodes")
    conn.execute(
        """
        CREATE TABLE graph_nodes (
            node_id TEXT PRIMARY KEY,
            node_type TEXT NOT NULL,
            label TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE graph_edges (
            src TEXT NOT NULL,
            rel TEXT NOT NULL,
            dst TEXT NOT NULL,
            PRIMARY KEY (src, rel, dst)
        )
        """
    )
    conn.execute("CREATE INDEX idx_graph_edges_dst ON graph_edges(dst, rel)")
    conn.execute("CREATE INDEX idx_graph_edges_src ON graph_edges(src, rel)")

    nodes: set[tuple[str, str, str]] = set()
    edges: set[tuple[str, str, str]] = set()

    for doc in docs:
        if doc.source_type == "module_note":
            mod_node = f"module:{doc.module}"
            note_node = f"note:{doc.doc_id}"
            nodes.add((mod_node, "module", doc.module))
            nodes.add((note_node, "module_note", doc.doc_id))
            edges.add((mod_node, "HAS_NOTE", note_node))
            continue

        t_node = f"ticket:{doc.doc_id}"
        nodes.add((t_node, "ticket", doc.doc_id))

        mod_node = f"module:{doc.module}"
        nodes.add((mod_node, "module", doc.module))
        edges.add((t_node, "IN_MODULE", mod_node))

        role_node = f"role:{doc.resolved_by_role}"
        nodes.add((role_node, "role", doc.resolved_by_role))
        edges.add((t_node, "RESOLVED_BY", role_node))

        for code in doc.error_codes:
            c_node = f"error:{code.upper()}"
            nodes.add((c_node, "error_code", code.upper()))
            edges.add((t_node, "HAS_ERROR", c_node))
            edges.add((c_node, "ERROR_IN_MODULE", mod_node))

        for cfg in doc.config_keys:
            k_node = f"config:{cfg}"
            nodes.add((k_node, "config_key", cfg))
            edges.add((t_node, "USES_CONFIG", k_node))

        for svc in doc.services:
            s_node = f"component:{svc}"
            nodes.add((s_node, "component", svc))
            edges.add((t_node, "AFFECTS_COMPONENT", s_node))

        for obj in doc.internal_objects:
            o_node = f"component:{obj}"
            nodes.add((o_node, "component", obj))
            edges.add((t_node, "AFFECTS_COMPONENT", o_node))

        for hf in doc.hotfixes:
            h_node = f"hotfix:{hf}"
            nodes.add((h_node, "hotfix", hf))
            edges.add((t_node, "FIXED_BY_HOTFIX", h_node))

    conn.executemany(
        "INSERT OR IGNORE INTO graph_nodes (node_id, node_type, label) VALUES (?, ?, ?)",
        sorted(nodes),
    )
    conn.executemany(
        "INSERT OR IGNORE INTO graph_edges (src, rel, dst) VALUES (?, ?, ?)",
        sorted(edges),
    )


def lookup_error_codes(conn: sqlite3.Connection, error_codes: list[str]) -> tuple[list[GraphHit], set[str], set[str]]:
    """Find tickets linked to query error codes.

    Returns (hits, known_codes, unknown_codes).
    """
    hits: list[GraphHit] = []
    known: set[str] = set()
    unknown: set[str] = set()

    for raw in error_codes:
        code = raw.upper()
        node = f"error:{code}"
        exists = conn.execute(
            "SELECT 1 FROM graph_nodes WHERE node_id = ? AND node_type = 'error_code'", (node,)
        ).fetchone()
        if not exists:
            unknown.add(code)
            continue
        known.add(code)
        rows = conn.execute(
            "SELECT src FROM graph_edges WHERE dst = ? AND rel = 'HAS_ERROR' ORDER BY src",
            (node,),
        ).fetchall()
        for (src,) in rows:
            tid = src.split(":", 1)[1]
            hits.append(
                GraphHit(
                    ticket_id=tid,
                    via_node=code,
                    edge_type="HAS_ERROR",
                    path=f"query --[MENTIONS]--> {code} <--[HAS_ERROR]-- {tid}",
                )
            )
    return hits, known, unknown


def lookup_neighbors(conn: sqlite3.Connection, doc_id: str) -> list[str]:
    """Return 2-hop graph paths for a ticket (shared error codes, components, hotfixes)."""
    t_node = f"ticket:{doc_id}"
    rows = conn.execute(
        """
        SELECT e1.rel, e1.dst, e2.src
        FROM graph_edges e1
        JOIN graph_edges e2 ON e1.dst = e2.dst AND e1.rel = e2.rel
        WHERE e1.src = ? AND e2.src != ? AND e1.rel IN ('HAS_ERROR', 'AFFECTS_COMPONENT', 'FIXED_BY_HOTFIX', 'USES_CONFIG')
        ORDER BY e1.rel, e1.dst, e2.src
        LIMIT 10
        """,
        (t_node, t_node),
    ).fetchall()
    paths: list[str] = []
    for rel, mid, other in rows:
        other_id = other.split(":", 1)[1]
        mid_label = mid.split(":", 1)[1]
        paths.append(f"{doc_id} --[{rel}]--> {mid_label} <--[{rel}]-- {other_id}")
    return paths


def graph_stats(conn: sqlite3.Connection) -> dict[str, int]:
    """Return node and edge counts grouped by type."""
    n_nodes = conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0]
    n_edges = conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
    return {"nodes": int(n_nodes), "edges": int(n_edges)}
