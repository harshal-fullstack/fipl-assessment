"""Hybrid retrieval index and query engine (BM25 + word TF-IDF + char n-gram TF-IDF + graph boost + clause fusion)."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .graph import build_graph_tables, graph_stats, lookup_error_codes, lookup_neighbors
from .knowledge_base import KBDocument, load_full_kb
from .normalize import (
    extract_error_codes,
    prepare_search_text,
    simple_stem,
    split_clauses,
    tokenize,
)


@dataclass
class RetrievalHit:
    doc: KBDocument
    score: float  # calibrated [0, 1] relevance
    bm25_score: float
    word_tfidf: float
    char_tfidf: float
    graph_boost: float
    exact_error_match: bool
    matched_clause: str | None = None
    graph_paths: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    all_hits: list[RetrievalHit]
    ticket_hits: list[RetrievalHit]
    module_hits: list[RetrievalHit]
    query_error_codes: list[str]
    known_error_codes: list[str]
    unknown_error_codes: list[str]
    graph_paths: list[str]
    clauses_used: list[str]


def _bm25_tokens(text: str, expand_synonyms: bool = False) -> list[str]:
    return [simple_stem(t) for t in tokenize(text, expand_synonyms=expand_synonyms, drop_stopwords=True)]


def build_index(tickets_path: Path, modules_dir: Path, db_path: Path) -> dict[str, Any]:
    """Deterministically build SQLite KB + FTS5 + Knowledge Graph index."""
    docs = load_full_kb(tickets_path, modules_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE kb_docs (
                seq INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL,
                doc_id TEXT NOT NULL,
                source_type TEXT NOT NULL,
                module TEXT NOT NULL,
                raw_module TEXT,
                title TEXT NOT NULL,
                search_text TEXT NOT NULL,
                search_norm TEXT NOT NULL,
                public_text TEXT NOT NULL,
                technical_text TEXT NOT NULL,
                root_cause TEXT NOT NULL,
                resolution_steps_json TEXT NOT NULL,
                resolved_by_role TEXT NOT NULL,
                error_codes_json TEXT NOT NULL,
                config_keys_json TEXT NOT NULL,
                hotfixes_json TEXT NOT NULL,
                services_json TEXT NOT NULL,
                internal_objects_json TEXT NOT NULL,
                is_non_support INTEGER NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_kb_docs_doc_id ON kb_docs(doc_id)")
        conn.execute("CREATE INDEX idx_kb_docs_type ON kb_docs(source_type)")

        # Optional FTS5 table for external inspection / MCP full-text search
        has_fts5 = False
        try:
            conn.execute(
                "CREATE VIRTUAL TABLE kb_fts USING fts5(chunk_id UNINDEXED, doc_id UNINDEXED, title, search_norm)"
            )
            has_fts5 = True
        except sqlite3.OperationalError:
            has_fts5 = False

        for seq, d in enumerate(docs):
            search_norm = prepare_search_text(d.search_text, expand_synonyms=True)
            conn.execute(
                """
                INSERT INTO kb_docs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq,
                    d.chunk_id,
                    d.doc_id,
                    d.source_type,
                    d.module,
                    d.raw_module,
                    d.title,
                    d.search_text,
                    search_norm,
                    d.public_text,
                    d.technical_text,
                    d.root_cause,
                    json.dumps(d.resolution_steps, ensure_ascii=False),
                    d.resolved_by_role,
                    json.dumps(d.error_codes, ensure_ascii=False),
                    json.dumps(d.config_keys, ensure_ascii=False),
                    json.dumps(d.hotfixes, ensure_ascii=False),
                    json.dumps(d.services, ensure_ascii=False),
                    json.dumps(d.internal_objects, ensure_ascii=False),
                    int(d.is_non_support),
                ),
            )
            if has_fts5:
                conn.execute(
                    "INSERT INTO kb_fts (chunk_id, doc_id, title, search_norm) VALUES (?, ?, ?, ?)",
                    (d.chunk_id, d.doc_id, d.title, search_norm),
                )

        build_graph_tables(conn, docs)

        content_hash = hashlib.sha256(
            json.dumps([d.chunk_id + ":" + d.search_text for d in docs], ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        gstats = graph_stats(conn)
        meta = {
            "total_chunks": len(docs),
            "ticket_count": sum(1 for d in docs if d.source_type == "ticket"),
            "module_chunk_count": sum(1 for d in docs if d.source_type == "module_note"),
            "graph_nodes": gstats["nodes"],
            "graph_edges": gstats["edges"],
            "fts5_enabled": has_fts5,
            "content_sha256": content_hash,
        }
        conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.executemany(
            "INSERT INTO index_meta (key, value) VALUES (?, ?)",
            [(k, json.dumps(v)) for k, v in sorted(meta.items())],
        )
        conn.commit()
        return meta
    finally:
        conn.close()


class HybridRetriever:
    """In-memory hybrid retriever loaded deterministically from kb.sqlite."""

    def __init__(self, db_path: Path):
        if not db_path.exists():
            raise FileNotFoundError(
                f"Index not found at {db_path}. Run: python -m solution index --tickets data/tickets/past_tickets.json"
            )
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.docs: list[KBDocument] = []
        self.search_norms: list[str] = []
        self.doc_by_id: dict[str, KBDocument] = {}
        self.valid_source_ids: set[str] = set()
        self.known_error_codes: set[str] = set()
        self._load_docs()
        self._build_bm25()
        self._build_tfidf()

    def close(self) -> None:
        self.conn.close()

    def _load_docs(self) -> None:
        rows = self.conn.execute(
            """
            SELECT chunk_id, doc_id, source_type, module, raw_module, title, search_text,
                   search_norm, public_text, technical_text, root_cause, resolution_steps_json,
                   resolved_by_role, error_codes_json, config_keys_json, hotfixes_json,
                   services_json, internal_objects_json, is_non_support
            FROM kb_docs ORDER BY seq
            """
        ).fetchall()
        for r in rows:
            doc = KBDocument(
                chunk_id=r[0],
                doc_id=r[1],
                source_type=r[2],
                module=r[3],
                raw_module=r[4],
                title=r[5],
                search_text=r[6],
                public_text=r[8],
                technical_text=r[9],
                root_cause=r[10],
                resolution_steps=json.loads(r[11]),
                resolved_by_role=r[12],
                error_codes=json.loads(r[13]),
                config_keys=json.loads(r[14]),
                hotfixes=json.loads(r[15]),
                services=json.loads(r[16]),
                internal_objects=json.loads(r[17]),
                is_non_support=bool(r[18]),
            )
            self.docs.append(doc)
            self.search_norms.append(r[7])
            self.valid_source_ids.add(doc.doc_id)
            if doc.source_type == "ticket":
                self.doc_by_id[doc.doc_id] = doc
            for c in doc.error_codes:
                self.known_error_codes.add(c.upper())

    def _build_bm25(self) -> None:
        self.bm25_doc_tfs: list[Counter[str]] = []
        self.bm25_doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for d in self.docs:
            toks = _bm25_tokens(d.search_text, expand_synonyms=True)
            tf = Counter(toks)
            self.bm25_doc_tfs.append(tf)
            self.bm25_doc_lens.append(len(toks) or 1)
            for term in tf:
                df[term] += 1
        n_docs = len(self.docs) or 1
        self.bm25_avgdl = sum(self.bm25_doc_lens) / n_docs
        self.bm25_idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def _build_tfidf(self) -> None:
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=r"[a-z0-9][a-z0-9-]*",
        )
        self.word_mat = self.word_vec.fit_transform(self.search_norms)

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        )
        self.char_mat = self.char_vec.fit_transform(self.search_norms)

    def _bm25_scores(self, query_text: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_toks = _bm25_tokens(query_text, expand_synonyms=True)
        scores = np.zeros(len(self.docs), dtype=np.float64)
        if not q_toks:
            return scores
        seen = Counter(q_toks)
        for idx, tf in enumerate(self.bm25_doc_tfs):
            dl = self.bm25_doc_lens[idx]
            denom_base = k1 * (1.0 - b + b * dl / self.bm25_avgdl)
            s = 0.0
            for term, q_w in seen.items():
                freq = tf.get(term)
                if not freq:
                    continue
                idf = self.bm25_idf.get(term, 0.0)
                # Slightly cap repeated query terms
                s += idf * min(q_w, 2) * (freq * (k1 + 1.0)) / (freq + denom_base)
            scores[idx] = s
        return scores

    def _score_single_query(
        self,
        query_text: str,
        graph_hit_map: dict[str, list[str]],
        has_unknown_code: bool,
        has_known_code: bool,
    ) -> list[RetrievalHit]:
        q_norm = prepare_search_text(query_text, expand_synonyms=True)
        if not q_norm:
            return []

        bm25_raw = self._bm25_scores(query_text)
        # Use absolute Okapi saturation instead of max-normalization so weak/out-of-KB
        # queries do not get artificially inflated toward 1.0.
        bm25_norm = bm25_raw / (bm25_raw + 12.0)

        w_q = self.word_vec.transform([q_norm])
        w_sim = cosine_similarity(w_q, self.word_mat).ravel()

        c_q = self.char_vec.transform([q_norm])
        c_sim = cosine_similarity(c_q, self.char_mat).ravel()

        # Reciprocal rank fusion bonus for consensus between lexical & n-gram views
        n = len(self.docs)
        order_bm25 = np.argsort(-bm25_raw)
        order_word = np.argsort(-w_sim)
        order_char = np.argsort(-c_sim)
        rank_b = np.empty(n, dtype=np.float64)
        rank_w = np.empty(n, dtype=np.float64)
        rank_c = np.empty(n, dtype=np.float64)
        rank_b[order_bm25] = np.arange(1, n + 1)
        rank_w[order_word] = np.arange(1, n + 1)
        rank_c[order_char] = np.arange(1, n + 1)
        rrf = (1.0 / (25.0 + rank_b)) + (1.0 / (25.0 + rank_w)) + (1.0 / (25.0 + rank_c))
        rrf_max = 3.0 / 26.0
        rrf_norm = rrf / rrf_max

        hits: list[RetrievalHit] = []
        for idx, doc in enumerate(self.docs):
            # Absolute multi-signal relevance: requires real TF-IDF/char overlap AND BM25 evidence
            lex_strength = 0.42 * float(bm25_norm[idx]) + 0.34 * float(w_sim[idx]) + 0.24 * float(c_sim[idx])
            exact_match = doc.doc_id in graph_hit_map
            g_boost = 0.48 if exact_match else 0.0

            # Small consensus bump only when both TF-IDF and BM25 show genuine overlap
            consensus = (
                0.08 * float(rrf_norm[idx])
                if (float(w_sim[idx]) >= 0.16 and float(bm25_raw[idx]) >= 5.0)
                else 0.0
            )
            score = lex_strength + consensus + g_boost

            # If ticket contains a specific unknown error code (not in KB) and NO known error code,
            # penalize non-exact matches strongly to avoid fabricating citations.
            if has_unknown_code and not has_known_code and not exact_match:
                score *= 0.38

            # Clamp to [0, 1]
            score = max(0.0, min(1.0, score))
            paths = list(graph_hit_map.get(doc.doc_id, []))
            hits.append(
                RetrievalHit(
                    doc=doc,
                    score=round(score, 4),
                    bm25_score=round(float(bm25_raw[idx]), 4),
                    word_tfidf=round(float(w_sim[idx]), 4),
                    char_tfidf=round(float(c_sim[idx]), 4),
                    graph_boost=round(g_boost, 4),
                    exact_error_match=exact_match,
                    graph_paths=paths,
                )
            )
        hits.sort(key=lambda h: (-h.score, -h.bm25_score, h.doc.chunk_id))
        return hits

    def search(
        self,
        subject: str,
        description: str,
        attachments_text: str = "",
        top_k_tickets: int = 5,
        top_k_module_chunks: int = 5,
    ) -> RetrievalResult:
        """Full-query + clause-level multi-query hybrid retrieval with knowledge-graph expansion."""
        full_text = "\n".join(p for p in (subject, description, attachments_text) if p).strip()
        err_codes = extract_error_codes(full_text)
        g_hits, known_codes, unknown_codes = lookup_error_codes(self.conn, err_codes)

        graph_hit_map: dict[str, list[str]] = {}
        all_paths: list[str] = []
        for gh in g_hits:
            graph_hit_map.setdefault(gh.ticket_id, []).append(gh.path)
            all_paths.append(gh.path)

        has_unknown = bool(unknown_codes)
        has_known = bool(known_codes)

        # 1) Full-query retrieval
        best_by_chunk: dict[str, RetrievalHit] = {}
        for h in self._score_single_query(full_text, graph_hit_map, has_unknown, has_known):
            best_by_chunk[h.doc.chunk_id] = h

        # 2) Clause-level multi-query retrieval (helps compound/multi-issue tickets)
        clauses = split_clauses(f"{description} {attachments_text}".strip() or subject)
        if len(clauses) >= 2:
            for clause in clauses:
                clause_codes = extract_error_codes(clause)
                c_known = any(c in known_codes for c in clause_codes)
                c_unknown = any(c in unknown_codes for c in clause_codes)
                c_hits = self._score_single_query(
                    clause,
                    {k: v for k, v in graph_hit_map.items() if any(c in " ".join(v) for c in clause_codes)},
                    c_unknown,
                    c_known,
                )
                for h in c_hits[:5]:
                    prev = best_by_chunk.get(h.doc.chunk_id)
                    # Blend clause score slightly discounted so full-query relevance still anchors ranking
                    clause_boosted = min(1.0, round(h.score * 0.96, 4))
                    if prev is None or clause_boosted > prev.score:
                        h.score = clause_boosted
                        h.matched_clause = clause[:120]
                        best_by_chunk[h.doc.chunk_id] = h

        merged = sorted(best_by_chunk.values(), key=lambda h: (-h.score, -h.bm25_score, h.doc.chunk_id))

        # Deduplicate module chunks slightly while keeping top distinct bullets
        ticket_hits = [h for h in merged if h.doc.source_type == "ticket"][:top_k_tickets]
        module_hits = [h for h in merged if h.doc.source_type == "module_note"][:top_k_module_chunks]

        # Enrich with 2-hop graph paths for top matched tickets
        for th in ticket_hits[:2]:
            if th.score >= 0.30:
                extra_paths = lookup_neighbors(self.conn, th.doc.doc_id)
                for p in extra_paths:
                    if p not in all_paths:
                        all_paths.append(p)

        return RetrievalResult(
            all_hits=merged[: top_k_tickets + top_k_module_chunks],
            ticket_hits=ticket_hits,
            module_hits=module_hits,
            query_error_codes=err_codes,
            known_error_codes=sorted(known_codes),
            unknown_error_codes=sorted(unknown_codes),
            graph_paths=all_paths[:12],
            clauses_used=clauses,
        )
