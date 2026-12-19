---
candidate_name: "harshal patil"
github_repo: "https://github.com/harshal-fullstack/fipl-assessment.git"
llm_models: ["Google gemini-3.5-flash-lite (triage and grounded solutions)"]
embedding_model: "none"
retrieval: "Hybrid: Okapi BM25 + word/char TF-IDF + SQLite error-code graph + clause splitting"
storage: ["SQLite (kb_docs, FTS5, graph_nodes, graph_edges)"]
extensions_built: ["graphrag", "smarter_retrieval", "better_testing", "safety", "cost_speed", "mcp"]
avg_cost_usd_per_ticket: 0.0001
p95_latency_seconds: 1.78
---

# Report

## 1. Summary

I built a Python CLI assistant for ERP support tickets. It indexes 60 past tickets and 56 module-note chunks in SQLite, finds sources with hybrid search plus an error-code graph, and asks gemini-3.5-flash-lite for one grounded JSON decision . Strongest part: developer-only fixes are protected by code (`safety.py`, `rbac.py`), not just the prompt. When the knowledge base has no answer, the system abstains with no citations.

## 2. Architecture

```mermaid
flowchart LR
  A[New ticket JSON] --> B[safety.py: strip injection + mask PII]
  B --> C[retrieval.py + graph.py: BM25 + TF-IDF + error-code graph over SQLite]
  C --> D[llm.py: gemini-3.5-flash-lite, 1 JSON call]
  C -.no key / API fail.-> E[classifier.py + composer.py fallback]
  D --> F[Guards: fake-citation filter, confidence, technical-leak check]
  E --> F
  F --> G[Prediction JSONL]
  G --> H[rbac.py view: filter by role]
```

Trace of ticket **T-20003** ("One click gives two order numbers after a slow save on 9.2.6"):

1. `safety.py` cleans the text (no injection or PII found).
2. `retrieval.py` finds T-10043 (resolved by a developer, score 0.72).
3. The LLM decides: solvable, clear, module=sales (corrects the portal's wrong "finance"), requires_technical_team=true, visibility=technical_restricted.
4. `solution` holds only a safe escalation message. `technical_solution` holds the developer fix.
5. Code computes confidence (0.67).
6. `rbac.py` gives client and unassigned `dev_99` a null fix. Only assigned `dev_17` sees it.

Why this flow: sending the raw ticket straight to an LLM can hallucinate citations and leak developer fixes, so I retrieve locally first and enforce security in code.

## 3. How it decides

- **R1 (can AI handle it?):** The LLM sees the ticket plus retrieved sources. A genuine ERP issue (bug, error, how-to, unknown discrepancy) is solvable, even if the KB has no fix. Feature requests, data migration, training, licence quotes and client IT/hardware are not solvable (visibility manual, no solution). Fallback `classifier.py` uses keyword lists.
- **R2 (is it clear?):** Unclear if there is not enough to act on, for example the user says "no sample", "don't have the file" or "still deciding", or the text is very vague. Then it returns `missing_information` and a non-technical `suggested_rewrite`. Fallback: missing-info phrases and a minimum number of content words.
- **R4 (needs a developer?):** True only with software evidence: bug, hotfix, DB lock, stopped service, missing fonts, spooler fault, duplicate save (T-20003, T-20011, T-20014). False for settings, permissions, passwords, filters, print choices. Fallback uses technical keywords and the `resolved_by_role` of the matched error code.
- **R5 (who sees what?):** Three code layers. (1) `safety.py` strips English and Hinglish injection from input. (2) `sanitize_public_text()` removes hotfix codes (`HF-...`), UPPER_SNAKE tables/queues and `*-worker/-handler` services from public fields. (3) `rbac.py` takes role only from CLI flags `--role`, `--user`, `--assigned-to`, never from ticket text. `technical_solution` shows only if role is developer and user equals a non-empty assigned_to. Everyone else gets null.

## 4. Finding the right sources

- **Knowledge base:** 60 past tickets and 56 module-note chunks (one chunk per bullet or paragraph, parent ID kept, e.g. MOD-FINANCE) in SQLite with FTS5. The portal's module label is noisy, so I infer module from error-code prefix and text.
- **Query prep:** extract error codes, normalize Hinglish and ERP synonyms (voided/cancelled, slip/payslip), and split multi-issue tickets into clauses (T-20011 to T-20014).
- **Scoring:** saturated BM25, word TF-IDF, char n-gram TF-IDF (typos), plus graph boost +0.48 for an exact error-code match. Unknown codes (FIN-STMT-733 in T-20018) get a penalty (x0.38) so no fake citation appears.
- **Why not simpler:** whole-file search buries a single bullet, and plain BM25 fails on Hinglish, synonyms and compound tickets.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Hybrid retrieval (BM25 + word/char TF-IDF + clause splitting) | Single-query BM25 | Handles synonyms, typos, Hinglish, multi-issue tickets | citation_hit_rate 0.9333 (14/15); compound tickets T-20011 to T-20015 |
| Chunked notes + SQLite error-code graph | Whole .txt files + keyword search | Bullet-level precision, exact code link, penalty for unknown codes | 116 nodes / 192 edges; T-20018 returned `citations: []`, zero fake citations |
| One LLM call (flash-lite) + local fallback | Multiple calls or slow reasoning model (gemini-3.5-flash took 47s) | Fast, cheap, works without an API key | p95 1.78s; $0.0001/ticket; T-20008, T-20009 fixed (0.8667 to 0.9333) |
| Deterministic safety + RBAC in code | Only "hide the fix" in the prompt | Injection cannot bypass code checks | test_suite.py 10/10; 0 leaks across 20 tickets x 3 unauthorized roles; T-90001, T-90003 |
| MCP server + extra test suite | Only the 4 required CLI commands | Reusable from IDE/AI clients; covers edge cases | 12 synthetic tickets, 10/10 tests pass |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.8333 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.9333 |
| avg_cost_usd_per_ticket | 0.0001 |

Other numbers: module accuracy 19/20; latency p50 1.36s, p95 1.78s, max 2.84s; zero false citations on empty-gold tickets T-20016 to T-20020.

Three tickets I got wrong:

- **T-20005 (supplier file refuses parts):** returned `citations: []`, gold was T-10047. No sample part code in the ticket, so the LLM over-abstained. Fix: tell the prompt to cite a conditional match while still asking for the missing info.
- **T-20016 (workshop needed):** `is_clear: true` (gold false) and module `hr_payroll` (gold `other`). It missed "still deciding topic and number of people" and was misled by the word "staff". Fix: check missing scope/attendees for non-support tickets; default training to `other`.
- **T-20020 (half day lost):** `is_clear: false` (gold true). The model confused "KB has no answer" with "ticket is unclear". Fix: define the two separately in the prompt with few-shot examples.

Extra testing: 12 synthetic tickets in `tests/extra_test_tickets.jsonl` (Hinglish, injection, PII, unknown code, multi-issue) and `tests/test_suite.py` (10/10 passed).

## 7. Limitations and next steps

**Limitations**
- Small KB (60 tickets, 5 module notes), so rare new issues get low confidence or abstention.
- Retrieval is lexical only, so paraphrases rely more on the LLM.
- The clarity vs "no KB answer" boundary flips on edge cases (T-20016, T-20020).

**With one more week**
- Add local dense embeddings (bge-small-en) and a reranker.
- Build a larger labeled set (100+ tickets, including Hinglish) and check confidence calibration.
- Add LLM-as-judge scoring of solution quality.
- Add retry/backoff, a persistent cache, a Dockerfile, and real HTTP auth around RBAC.

**Assumptions**
- Portal `module` is only a weak hint.
- Genuine support tickets with no KB answer (T-20018 to T-20020) count as `solvable_by_ai = true`, per `data/README.md`.
- Assigned-developer check needs exact, non-empty match of `--user` and `--assigned-to`.
- Cost is estimated at $0.05/1M input and $0.20/1M output tokens.
