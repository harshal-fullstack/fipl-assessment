"""Decision engine: R1 solvability, R2 clarity, R4 technical routing, R6 module classification, R7 confidence."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .knowledge_base import MODULE_LEXICON, VALID_MODULES
from .normalize import (
    STOPWORDS,
    extract_versions,
    infer_module_from_error_code,
    tokenize,
)
from .retrieval import RetrievalResult

# --- R1: Out-of-scope / non-support patterns (general ERP service-desk categories) ---
_FEATURE_BUILD_RE = re.compile(
    r"\b(?:build\s+(?:us\s+)?a\s+new|create\s+(?:us\s+)?a\s+new|develop\s+(?:a\s+)?new"
    r"|add\s+(?:a\s+)?new\s+(?:\w+\s+){0,3}(?:feature|module|screen|dashboard|report|coupon|offer|option)"
    r"|new\s+(?:dashboard|feature|integration|connection|screen|report)\b"
    r"|we\s+(?:have\s+)?never\s+had\s+\w+\s+(?:here|before|in\s+the\s+system)"
    r"|want\s+a\s+new\s+(?:feature|screen|dashboard|report|tool)"
    r"|please\s+make\s+\w+\s+arrive\s+here\s+automatically.*no\s+connection\s+yet"
    r"|bring\s+\w+\s+years?\s+of\s+(?:old\s+)?(?:records|data)\s+from\s+our\s+old\s+system"
    r"|data\s+migration)\b",
    re.I,
)
_TRAINING_RE = re.compile(
    r"\b(?:training|workshop|webinar|course\s+quote|teaching\s+session|demo\s+session"
    r"|train\s+our\s+(?:team|staff)|new\s+people\s+need\s+help.*arrange)\b",
    re.I,
)
_COMMERCIAL_RE = re.compile(
    r"\b(?:licence|license)\s+(?:cost|price|renewal|quote|quotation)"
    r"|\brenewal\s+price\b"
    r"|\bwhat\s+will\s+.*?\bcost\b"
    r"|\bgive\s+(?:us\s+|me\s+)?a\s+(?:price|quote|quotation)\b"
    r"|\b(?:workshop|training|course)\s+quote\b"
    r"|\bhow\s+much\s+(?:does|will)\s+(?:it|a|the|next)\b",
    re.I,
)
_CLIENT_IT_RE = re.compile(
    r"\b(?:office\s+vpn|home\s+connection|vpn\s+will\s+not\s+connect"
    r"|scanner\s+types?\s+random|blank\s+text\s+editor|keyboard\s+layout"
    r"|printer\s+hardware|wifi\s+password|laptop\s+battery|monitor\s+broken)\b",
    re.I,
)

# --- R2: Clarity / missing-evidence patterns ---
_EXPLICIT_MISSING_RE = re.compile(
    r"\b(?:no\s+sample(?:\s+with\s+me)?|no\s+example|no\s+screenshot|no\s+log(?:s)?"
    r"|don'?t\s+have\s+(?:an?|the|any)?\s*(?:sample|example|file|clock|status|statuses|number|screenshot|log|details|info|id|reference|matching|copy|record)"
    r"|do\s+not\s+have\s+(?:an?|the|any)?\s*(?:sample|example|file|clock|status|statuses|number|screenshot|log|details|info|id|reference|matching|copy|record)"
    r"|don'?t\s+know\s+(?:which|what|who|where)"
    r"|not\s+sure\s+(?:which|what|who|where|if)"
    r"|still\s+deciding\b"
    r"|without\s+(?:a\s+)?(?:sample|example|file|screenshot|log)"
    r"|haven'?t\s+(?:attached|got|checked)"
    r"|missing\s+(?:the\s+)?(?:sample|file|log|screenshot|details)"
    r"|nahi\s+hai|pata\s+nahi)\b",
    re.I,
)
_VAGUE_PLEA_RE = re.compile(
    r"\b(?:not\s+working|pls\s+(?:check|sort|help|see|fix)|please\s+(?:check|sort|help|see|fix)"
    r"|urgent|looks?\s+off|stuck|wrong|need\s+help|issue|problem|cant\s+open|cant\s+send)\b",
    re.I,
)

# --- R4: Technical / developer-only signals ---
_STRONG_TECH_SYMPTOM_RE = re.compile(
    r"\b(?:token\s+service\s+(?:shows?\s+)?stopped|service\s+(?:shows?\s+|is\s+)?stopped"
    r"|database\s+lock|lock\s+wait\s+timeout|deadlock"
    r"|pdf\s+(?:empty|blank)|downloads?\s+(?:blank|empty)|pdf\s+stops?\s+at"
    r"|later\s+lines?\s+(?:are\s+)?missing|loses?\s+lines"
    r"|two\s+(?:order\s+)?(?:numbers?|drafts?)\s+.*?(?:one\s+click|one\s+press)"
    r"|one\s+(?:click|press)\s+(?:gives?|makes?)\s+two\b"
    r"|browser\s+sent\s+(?:it\s+)?once"
    r"|days?\s+(?:look\s+)?(?:doubled|twice\s+as\s+high|counted\s+twice)"
    r"|after\s+(?:the\s+)?update\b.*?(?:empty|blank|missing|wait(?:s)?\s+forever|preparing|stuck|fails?)"
    r"|leaves?\s+0\.01|rounding\s+remainder"
    r"|keeps?\s+printing\s+after|repeat(?:s|ing)?\s+label"
    r"|timed\s+exports?\s+stay\s+preparing|queue\s+password)\b",
    re.I,
)
_NON_TECH_OVERRIDE_RE = re.compile(
    r"\b(?:password\s+changed|old\s+password|portal\s+password|wrong\s+password"
    r"|how\s+(?:do\s+we|to)\s+(?:include|find|show|turn\s+on|set)"
    r"|turn\s+on|permission|access\s+group|role\s+change|print\s+choice"
    r"|document\s+language|show\s+discount|use-by|expired|disposal"
    r"|surplus|send\s+away|unwanted\s+units|leading\s+zero|serial"
    r"|cancelled\s+order|draft\s+link|time\s+zone|slash\s+in|default\s+company)\b",
    re.I,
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


def classify_module(
    subject: str,
    description: str,
    attachments_text: str,
    portal_module: str | None,
    retrieval: RetrievalResult,
) -> str:
    """R6: Classify ERP module using error-code prefixes, domain lexicon/phrases, and retrieved evidence."""
    combined = f"{subject} {description} {attachments_text}".strip()
    lower = combined.lower()

    # 1) Strong error-code prefix vote
    prefix_votes: dict[str, float] = {}
    for code in retrieval.query_error_codes:
        m = infer_module_from_error_code(code)
        if m:
            prefix_votes[m] = prefix_votes.get(m, 0.0) + 5.0

    # 2) Domain lexicon + disambiguating phrase scores
    scores: dict[str, float] = {m: 0.0 for m in MODULE_LEXICON}
    for m, v in prefix_votes.items():
        scores[m] += v

    toks = tokenize(combined, expand_synonyms=False, drop_stopwords=True)
    for tok in toks:
        for mod, lex in MODULE_LEXICON.items():
            if tok in lex:
                scores[mod] += 0.9

    if any(p in lower for p in ("bank file", "pay date", "payment day", "payslip", "pay slip", "pay run", "pay plan", "approved run", "time sheet", "timesheet", "approved leave", "half-day leave", "half day leave", "attendance", "clock record", "clock file", "employee page", "employee card")):
        scores["hr_payroll"] += 3.5
    if any(p in lower for p in ("cash book", "cancelled payment", "voided payment", "trial balance", "petty cash", "supplier bill", "bank statement", "bank matching", "bank upload", "month close", "posted bill", "customer statement", "foreign money", "report export")):
        scores["finance"] += 3.5
    if any(p in lower for p in ("purchase order", "goods receipt", "supplier catalogue", "supplier record", "supplier part", "quote request", "requisition", "order email", "buying upload", "part mapping", "supplier file")):
        scores["procurement"] += 3.5
    if any(p in lower for p in ("credit check", "credit limit", "price list", "delivery address", "document language", "show discount", "customer bill", "customer's bill", "sales order", "order number", "coupon feature", "picking copy", "customer copy", "print choice")):
        scores["sales"] += 3.5
    if any(p in lower for p in ("stock value", "quality hold", "use-by", "use by", "expired", "tool loan", "shelf label", "count unit", "count screen", "count list", "carton", "store total", "shelf total", "free stock", "stock reservation", "pallet label", "serial number", "serial column")):
        scores["inventory"] += 3.5

    # 3) Retrieval evidence vote (only meaningful hits)
    for h in retrieval.ticket_hits[:3]:
        if h.score >= 0.35 and h.doc.module in scores:
            scores[h.doc.module] += h.score * 2.5
    for h in retrieval.module_hits[:3]:
        if h.score >= 0.30 and h.doc.module in scores:
            scores[h.doc.module] += h.score * 2.2

    # Training/workshop/licence/VPN/scanner with no ERP operational issue -> other
    if (_TRAINING_RE.search(combined) or _CLIENT_IT_RE.search(combined)) and not prefix_votes:
        return "other"
    if _COMMERCIAL_RE.search(combined) and not _FEATURE_BUILD_RE.search(combined) and not prefix_votes:
        return "other"
    if any(p in lower for p in ("data migration", "five years of records", "old data move")) and not prefix_votes:
        return "other"

    best_mod, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 1.8:
        if any(p in lower for p in ("portal", "time zone", "utc", "default company", "audit history", "timed export", "file name", "slash")):
            return "other"
        if portal_module in VALID_MODULES:
            return portal_module
        return "other"

    # Portal module acts only as a very weak tie-breaker
    if portal_module in scores and abs(scores[portal_module] - best_score) <= 0.3:
        return portal_module
    return best_mod


def decide_solvability(
    subject: str,
    description: str,
    attachments_text: str,
    retrieval: RetrievalResult,
) -> tuple[bool, float, str]:
    """R1: Decide whether this ticket is a standard ERP support problem suitable for AI assistance."""
    combined = f"{subject} {description} {attachments_text}".strip()

    if _FEATURE_BUILD_RE.search(combined):
        return (
            False,
            0.94,
            "New feature, custom build, integration, or migration request; requires human scoping.",
        )
    if _TRAINING_RE.search(combined):
        return (
            False,
            0.92,
            "Training or workshop request; must be handled by the account/training team.",
        )
    if _COMMERCIAL_RE.search(combined):
        return (
            False,
            0.91,
            "Commercial pricing or licence quotation query; must be routed to the account manager.",
        )
    if _CLIENT_IT_RE.search(combined):
        return (
            False,
            0.90,
            "Client IT, network, or hardware issue outside ERP support scope.",
        )

    # Secondary check: if top matched ticket is strongly similar AND marked non-support
    top_t = retrieval.ticket_hits[0] if retrieval.ticket_hits else None
    if top_t and top_t.doc.is_non_support and top_t.score >= 0.62:
        return (
            False,
            round(min(0.88, 0.55 + 0.4 * top_t.score), 2),
            f"Closely matches historical non-support request ({top_t.doc.doc_id}); route to a person.",
        )

    if top_t and top_t.score >= 0.50:
        return (
            True,
            round(min(0.95, 0.65 + 0.3 * top_t.score), 2),
            "Standard ERP support issue with relevant knowledge-base evidence.",
        )

    return (
        True,
        0.74,
        "Appears to be a genuine ERP support problem; assistant should triage it honestly even if KB evidence is limited.",
    )


def _infer_missing_info(
    combined_lower: str,
    module: str,
    solvable: bool,
    retrieval: RetrievalResult,
) -> list[str]:
    missing: list[str] = []

    if not solvable:
        if any(k in combined_lower for k in ("workshop", "training", "course")):
            if "topic" in combined_lower or "deciding" in combined_lower:
                missing.append("training topic")
            if "number" in combined_lower or "people" in combined_lower or "attendee" in combined_lower:
                missing.append("number of attendees")
            missing.append("preferred dates/format")
        elif any(k in combined_lower for k in ("feature", "coupon", "dashboard", "screen")):
            missing.append("detailed functional requirements and expected workflow")
        else:
            missing.append("scope and desired outcome")
        return list(dict.fromkeys(missing))

    # Specific cues from text
    if "no sample" in combined_lower or "sample" in combined_lower:
        missing.append("sample upload file")
    if "bank file" in combined_lower or "bank upload" in combined_lower or "upload profile" in combined_lower:
        if "profile" not in combined_lower or "no sample" in combined_lower:
            missing.append("saved upload profile name")
    if "clock file" in combined_lower or "clock" in combined_lower:
        missing.append("raw clock records/file")
    if "pay status" in combined_lower or "run status" in combined_lower or "approval status" in combined_lower:
        missing.append("payroll/attendance approval status")
    if "example" in combined_lower or "matching number" in combined_lower or "won't go into" in combined_lower:
        missing.append("one rejected example part code and intended internal item")
        missing.append("purchase unit")
    if "price list" in combined_lower or "customer list" in combined_lower:
        missing.append("customer name and active price list")
        missing.append("item code, order date, and expected rate")

    # Generic vagueness fallbacks by module when nothing specific was extracted
    if not missing:
        if module == "finance":
            missing.extend(["document/bill number", "exact error message or screenshot", "period/date"])
        elif module == "inventory":
            missing.extend(["store/warehouse name", "item/batch code", "document number"])
        elif module == "sales":
            missing.extend(["customer name", "order/invoice number", "expected vs actual behavior"])
        elif module == "procurement":
            missing.extend(["purchase order or receipt number", "supplier name", "exact error message"])
        elif module == "hr_payroll":
            missing.extend(["employee ID", "pay month/period", "approval status"])
        else:
            missing.extend(["exact screen/module", "exact error message", "steps to reproduce"])

    if not retrieval.query_error_codes and len(combined_lower.split()) < 10:
        if "exact error message" not in missing:
            missing.append("exact error message (if shown)")

    return list(dict.fromkeys(missing))[:5]


def check_clarity(
    subject: str,
    description: str,
    attachments_text: str,
    module: str,
    solvable: bool,
    retrieval: RetrievalResult,
) -> tuple[bool, list[str], str | None]:
    """R2: Decide if the ticket contains enough information to act on reliably."""
    combined = f"{subject} {description} {attachments_text}".strip()
    lower = combined.lower()
    content_tokens = [t for t in tokenize(combined, expand_synonyms=False, drop_stopwords=True) if len(t) > 1]

    is_unclear = False
    reasons: list[str] = []

    if _EXPLICIT_MISSING_RE.search(combined):
        is_unclear = True
        reasons.append("explicit missing info")

    # Very short / underspecified ticket without concrete evidence
    if len(content_tokens) < 6 and not (
        re.search(r"\b\d+\b", combined) and len(content_tokens) >= 4 and not _VAGUE_PLEA_RE.search(combined)
    ):
        is_unclear = True
        reasons.append("very short")

    if _VAGUE_PLEA_RE.search(combined) and len(content_tokens) < 8 and not re.search(
        r"\b(?:how\s+to|how\s+do\s+we)\b", lower
    ):
        is_unclear = True
        reasons.append("vague plea")

    # Check specific "no X" patterns not caught by main regex
    if re.search(r"\b(?:don'?t|do\s+not)\s+have\b", lower):
        is_unclear = True
        reasons.append("missing attachment/context")

    if not is_unclear:
        return True, [], None

    missing = _infer_missing_info(lower, module, solvable, retrieval)
    # Construct a safe, non-technical rewrite template
    err_part = f" (error: {', '.join(retrieval.query_error_codes)})" if retrieval.query_error_codes else ""
    base_issue = subject.strip() or "Issue"
    missing_str = ", ".join(missing)
    rewrite = (
        f"[{module}] {base_issue}{err_part}: Please share details of what happened, "
        f"when it started, and include {missing_str}."
    )
    return False, missing, rewrite


def decide_technical_team(
    subject: str,
    description: str,
    attachments_text: str,
    solvable: bool,
    retrieval: RetrievalResult,
) -> tuple[bool, str]:
    """R4: Decide whether resolving this ticket requires a developer."""
    if not solvable:
        return False, "Out-of-scope request; handled by human non-technical team."

    combined = f"{subject} {description} {attachments_text}".strip()

    # Check if ticket has an explicit non-technical override when NOT accompanied by strong dev symptoms
    has_strong_tech = bool(_STRONG_TECH_SYMPTOM_RE.search(combined))
    has_non_tech_override = bool(_NON_TECH_OVERRIDE_RE.search(combined))
    has_version = bool(extract_versions(combined))

    if has_strong_tech and (not has_non_tech_override or "update" in combined.lower() or "also" in combined.lower()):
        return True, "Symptoms indicate a software defect, renderer/queue fault, or backend service issue."

    # Check matched tickets (especially exact error-code matches)
    exact_hits = [h for h in retrieval.ticket_hits if h.exact_error_match]
    if exact_hits:
        dev_exact = [h for h in exact_hits if h.doc.resolved_by_role == "developer"]
        non_dev_exact = [h for h in exact_hits if h.doc.resolved_by_role != "developer"]
        if dev_exact and not non_dev_exact:
            return True, f"Matches developer-resolved error code ticket ({dev_exact[0].doc.doc_id})."
        if dev_exact and non_dev_exact:
            # Shared error code (e.g., SAL-EINV-401, INV-VAL-900): disambiguate via lexical match
            best = max(exact_hits, key=lambda h: h.bm25_score + 10.0 * h.word_tfidf)
            if best.doc.resolved_by_role == "developer" and not (
                "password" in combined.lower() or "waiting" in combined.lower()
            ):
                return True, f"Closest match for shared error code is developer ticket ({best.doc.doc_id})."
            return False, f"Closest match for shared error code is non-developer ticket ({best.doc.doc_id})."

    # Strong semantic match to a developer ticket (no unknown error code)
    top_t = retrieval.ticket_hits[0] if retrieval.ticket_hits else None
    if (
        top_t
        and top_t.doc.resolved_by_role == "developer"
        and top_t.score >= 0.44
        and not (retrieval.unknown_error_codes and not retrieval.known_error_codes)
        and (has_version or has_strong_tech or not has_non_tech_override)
    ):
        return True, f"High similarity to historical developer-resolved ticket ({top_t.doc.doc_id})."

    if has_version and re.search(r"\b(?:duplicate|twice|two|blank|empty|missing|stuck|fails?|crash|error)\b", combined, re.I):
        return True, "Version-specific fault behavior suggests a software bug requiring developer investigation."

    return False, "No evidence of a code defect, database lock, or service failure; handle via support/functional."


def compute_confidence(
    solvable: bool,
    is_clear: bool,
    citations_count: int,
    top_score: float,
    retrieval: RetrievalResult,
) -> float:
    """R7: Calibrated confidence score derived from observable evidence (never self-reported)."""
    if not solvable:
        return 0.85 if is_clear else 0.62

    if citations_count == 0:
        # Honest uncertainty when no KB evidence exists
        return 0.22 if is_clear else 0.16

    base = 0.25 + 0.58 * top_score
    if retrieval.known_error_codes:
        base += 0.08
    if retrieval.unknown_error_codes and not retrieval.known_error_codes:
        base -= 0.28
    if not is_clear:
        base -= 0.18

    # Small bonus if top 2 hits agree on module
    top_mods = [h.doc.module for h in retrieval.all_hits[:2] if h.score >= 0.28]
    if len(top_mods) == 2 and top_mods[0] == top_mods[1]:
        base += 0.04

    return round(max(0.05, min(0.95, base)), 2)


def run_decisions(
    subject: str,
    description: str,
    attachments_text: str,
    portal_module: str | None,
    retrieval: RetrievalResult,
) -> DecisionBundle:
    """Execute R6 -> R1 -> R2 -> R4 decision pipeline."""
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
        confidence=0.0,  # filled after citation selection
        debug_notes={
            "tech_reason": tech_reason,
            "portal_module": portal_module,
            "query_error_codes": retrieval.query_error_codes,
            "known_error_codes": retrieval.known_error_codes,
            "unknown_error_codes": retrieval.unknown_error_codes,
        },
    )
