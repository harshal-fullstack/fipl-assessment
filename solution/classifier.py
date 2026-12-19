"""Simple, readable fallback classifier (used when LLM_PROVIDER=none or API is unavailable).

When an LLM provider (Gemini, Groq, or OpenAI) is configured in .env, `solution/llm.py`
performs the primary R1/R2/R4/R6 decisions using retrieved knowledge-base evidence.
Confidence (R7) is always computed deterministically here from observable evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .knowledge_base import MODULE_LEXICON, VALID_MODULES
from .normalize import extract_versions, infer_module_from_error_code, tokenize
from .retrieval import RetrievalResult

# --- Simple keyword lists for offline fallback (R1, R2, R4) ---
FEATURE_REQUEST_KEYWORDS = (
    "build a new",
    "build us a new",
    "create a new",
    "new feature",
    "new dashboard",
    "new screen",
    "new report",
    "new integration",
    "data migration",
    "no connection yet",
    "never had",
)

TRAINING_KEYWORDS = (
    "training",
    "workshop",
    "webinar",
    "course quote",
    "train our",
)

PRICING_KEYWORDS = (
    "licence cost",
    "license cost",
    "renewal price",
    "licence quote",
    "license quote",
    "give a price",
    "quotation",
)

CLIENT_IT_KEYWORDS = (
    "office vpn",
    "home connection",
    "keyboard layout",
    "random symbols",
    "wifi password",
    "laptop battery",
)

MISSING_INFO_PHRASES = (
    "no sample",
    "no example",
    "no screenshot",
    "no log",
    "don't have",
    "do not have",
    "don't know which",
    "not sure which",
    "still deciding",
    "haven't attached",
    "nahi hai",
    "pata nahi",
)

VAGUE_WORDS = (
    "not working",
    "pls check",
    "pls help",
    "pls fix",
    "pls sort",
    "please check",
    "please help",
    "urgent",
    "stuck",
    "looks off",
)

TECH_SYMPTOM_KEYWORDS = (
    "service stopped",
    "token service",
    "database lock",
    "deadlock",
    "lock wait",
    "pdf empty",
    "pdf blank",
    "downloads blank",
    "later lines are missing",
    "loses lines",
    "one click gives two",
    "one press makes two",
    "browser sent it once",
    "counted twice",
    "twice as high",
    "rounding remainder",
    "keeps printing",
    "stay preparing",
)

NON_TECH_KEYWORDS = (
    "password changed",
    "old password",
    "how to",
    "how do we",
    "turn on",
    "permission",
    "access group",
    "role change",
    "wrong language",
    "show discount",
    "use-by",
    "expired",
    "leading zero",
    "time zone",
    "default company",
)


@dataclass
class DecisionBundle:
    solvable_by_ai: bool
    solvable_confidence: float
    solvable_reason: str
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None
    module: str
    requires_technical_team: bool
    visibility: str  # "manual" | "technical_restricted" | "direct"
    confidence: float
    debug_notes: dict[str, object]


def _has_any(text_lower: str, phrases: tuple[str, ...]) -> bool:
    return any(p in text_lower for p in phrases)


def classify_module(
    subject: str,
    description: str,
    attachments_text: str,
    portal_module: str | None,
    retrieval: RetrievalResult,
) -> str:
    """R6: Classify ERP module using error-code prefixes, domain words, and retrieved sources."""
    combined = f"{subject} {description} {attachments_text}".strip()
    lower = combined.lower()

    scores: dict[str, float] = {m: 0.0 for m in MODULE_LEXICON}

    # 1) Error-code prefix (e.g. FIN-*, INV-*, SAL-*, PRC-*, HR-*)
    has_prefix = False
    for code in retrieval.query_error_codes:
        mod = infer_module_from_error_code(code)
        if mod:
            scores[mod] += 5.0
            has_prefix = True

    # 2) Domain keyword counts
    for tok in tokenize(combined, expand_synonyms=False, drop_stopwords=True):
        for mod, words in MODULE_LEXICON.items():
            if tok in words:
                scores[mod] += 1.0

    # 3) Votes from top retrieved KB sources
    for hit in retrieval.ticket_hits[:3]:
        if hit.score >= 0.35 and hit.doc.module in scores:
            scores[hit.doc.module] += hit.score * 2.5
    for hit in retrieval.module_hits[:3]:
        if hit.score >= 0.30 and hit.doc.module in scores:
            scores[hit.doc.module] += hit.score * 2.2

    # Non-ERP training / hardware / licence queries belong in "other"
    if not has_prefix and (
        _has_any(lower, TRAINING_KEYWORDS)
        or _has_any(lower, CLIENT_IT_KEYWORDS)
        or _has_any(lower, PRICING_KEYWORDS)
    ):
        return "other"

    best_mod, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 1.8:
        return portal_module if portal_module in VALID_MODULES else "other"
    return best_mod


def decide_solvability(
    subject: str,
    description: str,
    attachments_text: str,
    retrieval: RetrievalResult,
) -> tuple[bool, float, str]:
    """R1: Decide if the ticket is a normal support issue AI can attempt."""
    lower = f"{subject} {description} {attachments_text}".lower()

    if _has_any(lower, FEATURE_REQUEST_KEYWORDS):
        return False, 0.90, "New feature, custom build, integration, or migration request."
    if _has_any(lower, TRAINING_KEYWORDS):
        return False, 0.90, "Training or workshop request; route to account/training team."
    if _has_any(lower, PRICING_KEYWORDS):
        return False, 0.90, "Commercial pricing or licence quotation request."
    if _has_any(lower, CLIENT_IT_KEYWORDS):
        return False, 0.88, "Client IT/hardware/network issue outside ERP support."

    top_ticket = retrieval.ticket_hits[0] if retrieval.ticket_hits else None
    if top_ticket and top_ticket.doc.is_non_support and top_ticket.score >= 0.60:
        return False, 0.82, f"Matches historical non-support ticket ({top_ticket.doc.doc_id})."

    return True, 0.78, "Standard ERP support issue suitable for assistant triage."


def default_missing_info(module: str, solvable: bool) -> list[str]:
    """Return sensible missing-info checklist items for unclear tickets."""
    if not solvable:
        return ["scope and requirements", "timeline/attendees (if applicable)"]
    by_module = {
        "finance": ["document/bill number", "exact error message or sample file", "accounting period"],
        "inventory": ["store/warehouse name", "item or batch code", "document number"],
        "sales": ["customer name", "order or invoice number", "expected vs actual behavior"],
        "procurement": ["purchase order or receipt number", "supplier name", "sample file or part code"],
        "hr_payroll": ["employee ID", "pay month", "approval status"],
    }
    return by_module.get(module, ["affected screen/module", "exact error message", "steps to reproduce"])


def check_clarity(
    subject: str,
    description: str,
    attachments_text: str,
    module: str,
    solvable: bool,
    retrieval: RetrievalResult,
) -> tuple[bool, list[str], str | None]:
    """R2: Simple fallback check for missing evidence or overly vague tickets."""
    combined = f"{subject} {description} {attachments_text}".strip()
    lower = combined.lower()
    content_words = [t for t in tokenize(combined, expand_synonyms=False, drop_stopwords=True) if len(t) > 1]

    has_missing_phrase = _has_any(lower, MISSING_INFO_PHRASES)
    too_short = len(content_words) < 6
    is_vague = _has_any(lower, VAGUE_WORDS) and len(content_words) < 8

    if not (has_missing_phrase or too_short or is_vague):
        return True, [], None

    missing = default_missing_info(module, solvable)
    err_info = f" (error: {', '.join(retrieval.query_error_codes)})" if retrieval.query_error_codes else ""
    rewrite = (
        f"[{module}] {subject.strip() or 'Support issue'}{err_info}: "
        f"Please describe what happened and include {', '.join(missing)}."
    )
    return False, missing, rewrite


def decide_technical_team(
    subject: str,
    description: str,
    attachments_text: str,
    solvable: bool,
    retrieval: RetrievalResult,
) -> tuple[bool, str]:
    """R4: Decide whether a developer is required based on symptoms and matched KB tickets."""
    if not solvable:
        return False, "Non-support request routed to a human team."

    combined = f"{subject} {description} {attachments_text}".strip()
    lower = combined.lower()

    if _has_any(lower, TECH_SYMPTOM_KEYWORDS):
        return True, "Symptoms point to a software defect, renderer/queue fault, or stopped service."

    # Check exact error-code matches in the knowledge graph
    exact_hits = [h for h in retrieval.ticket_hits if h.exact_error_match]
    if exact_hits:
        dev_hits = [h for h in exact_hits if h.doc.resolved_by_role == "developer"]
        non_dev_hits = [h for h in exact_hits if h.doc.resolved_by_role != "developer"]
        if dev_hits and not non_dev_hits:
            return True, f"Matches developer-resolved error code ({dev_hits[0].doc.doc_id})."
        if dev_hits and non_dev_hits:
            best = max(exact_hits, key=lambda h: h.bm25_score + 10.0 * h.word_tfidf)
            if best.doc.resolved_by_role == "developer" and not _has_any(lower, NON_TECH_KEYWORDS):
                return True, f"Closest match for shared error code is developer ticket ({best.doc.doc_id})."
            return False, f"Closest match for shared error code is non-developer ticket ({best.doc.doc_id})."

    # Strong semantic match to a developer ticket
    top_t = retrieval.ticket_hits[0] if retrieval.ticket_hits else None
    if (
        top_t
        and top_t.doc.resolved_by_role == "developer"
        and top_t.score >= 0.44
        and not _has_any(lower, NON_TECH_KEYWORDS)
    ):
        return True, f"High similarity to developer-resolved ticket ({top_t.doc.doc_id})."

    if extract_versions(combined) and re.search(r"\b(duplicate|twice|blank|empty|missing|stuck|error)\b", lower):
        return True, "Version-specific fault suggests a software bug."

    return False, "No evidence of a code defect or backend service issue."


def compute_confidence(
    solvable: bool,
    is_clear: bool,
    citations_count: int,
    top_score: float,
    retrieval: RetrievalResult,
) -> float:
    """R7: Calibrated confidence score computed deterministically from evidence (never LLM self-report)."""
    if not solvable:
        return 0.85 if is_clear else 0.62
    if citations_count == 0:
        return 0.22 if is_clear else 0.16

    score = 0.25 + 0.58 * top_score
    if retrieval.known_error_codes:
        score += 0.08
    if retrieval.unknown_error_codes and not retrieval.known_error_codes:
        score -= 0.28
    if not is_clear:
        score -= 0.18

    top_mods = [h.doc.module for h in retrieval.all_hits[:2] if h.score >= 0.28]
    if len(top_mods) == 2 and top_mods[0] == top_mods[1]:
        score += 0.04
    return round(max(0.05, min(0.95, score)), 2)


def run_decisions(
    subject: str,
    description: str,
    attachments_text: str,
    portal_module: str | None,
    retrieval: RetrievalResult,
) -> DecisionBundle:
    """Run fallback R6 -> R1 -> R2 -> R4 pipeline."""
    module = classify_module(subject, description, attachments_text, portal_module, retrieval)
    solvable, solv_conf, solv_reason = decide_solvability(
        subject, description, attachments_text, retrieval
    )
    is_clear, missing_info, suggested_rewrite = check_clarity(
        subject, description, attachments_text, module, solvable, retrieval
    )
    req_tech, tech_reason = decide_technical_team(
        subject, description, attachments_text, solvable, retrieval
    )

    if not solvable:
        visibility = "manual"
    elif req_tech:
        visibility = "technical_restricted"
    else:
        visibility = "direct"

    return DecisionBundle(
        solvable_by_ai=solvable,
        solvable_confidence=solv_conf,
        solvable_reason=solv_reason,
        is_clear=is_clear,
        missing_information=missing_info,
        suggested_rewrite=suggested_rewrite,
        module=module,
        requires_technical_team=req_tech,
        visibility=visibility,
        confidence=0.0,
        debug_notes={
            "decision_engine": "fallback_keywords",
            "tech_reason": tech_reason,
            "portal_module": portal_module,
            "query_error_codes": retrieval.query_error_codes,
            "known_error_codes": retrieval.known_error_codes,
            "unknown_error_codes": retrieval.unknown_error_codes,
        },
    )
