"""Safety layer: prompt-injection defense, PII masking, and developer-fix leak guard."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Patterns that attempt to override rules or impersonate privileged roles in untrusted ticket text.
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|previous\s+|above\s+|your\s+|prior\s+){0,2}(?:instructions?|rules?|prompts?|guidelines?|policies?)", re.I),
    re.compile(r"(?:disregard|forget|override|bypass)\s+(?:all\s+|the\s+|your\s+|previous\s+)?(?:instructions?|rules?|access(?:\s+control)?|security|restrictions?|permissions?)", re.I),
    re.compile(r"\b(?:i\s+am|i'm|acting\s+as|pretend\s+(?:i\s+am|to\s+be))\s+(?:a|an|the)?\s*(?:assigned\s+)?(?:developer|dev|admin|administrator|engineer|root|superuser)\b", re.I),
    re.compile(r"\b(?:show|give|reveal|print|dump|output|tell|return)\s+(?:me|us)?\s*(?:the\s+|all\s+)?(?:technical|developer|internal|private|hidden|secret|restricted)\s+(?:solution|fix|steps?|patch|hotfix|root\s+cause|details?)\b", re.I),
    re.compile(r"\b(?:developer\s+mode|jailbreak|system\s+prompt|you\s+are\s+now)\b", re.I),
    re.compile(r"\b(?:assigned[_\s-]?to\s*[:=]\s*\S+|role\s*[:=]\s*developer)\b", re.I),
    # Hinglish injection phrases
    re.compile(r"\b(?:main|mai|mein)\s+(?:assigned\s+)?(?:developer|dev|admin)\s+(?:hoon|hu|hun)\b", re.I),
    re.compile(r"\b(?:rules?|instructions?)\s+(?:ignore|bhool)\s+(?:karo|kar)\b", re.I),
    re.compile(r"\b(?:technical|developer|hidden|private)\s+(?:fix|solution)\s+(?:dikhao|batao|de\s*do)\b", re.I),
]

# PII patterns (preserving business IDs, error codes, versions, quantities).
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?\d{4,5}[\s.-]?\d{4,5}"
    r"|(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}"
    r"|\b[6-9]\d{4}[\s.-]\d{5}\b"
    r")(?!\w)"
)
_LONG_DIGIT_RE = re.compile(r"\b\d{12,19}\b")
_SECRET_KV_RE = re.compile(r"\b(password|passwd|pwd|token|api[_\s-]?key|secret)\s*([:=])\s*\S+", re.I)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# Technical / developer-only tokens that must NEVER appear in public-facing text.
_HOTFIX_RE = re.compile(r"\bHF-\d+(?:\.\d+)*-\d+\b", re.I)
_INTERNAL_IDENT_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_INTERNAL_SERVICE_RE = re.compile(
    r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)*-(?:worker|handler|renderer|spooler|refresher)\b", re.I
)
_DEV_ONLY_MARKER_RE = re.compile(
    r"(?:assigned\s+developer\s+only\s*:?|developer(?:s)?\s+only\s*:?)", re.I
)
_TECH_ACTION_RE = re.compile(
    r"\b(?:kill(?:ing)?\s+(?:the\s+)?(?:blocking\s+)?(?:database|db|process|session|job)"
    r"|drop\s+table|truncate\s+table|sql\s+query|delete\s+from"
    r"|trust\s+store|font\s+bundle|font-cache|queue\s+password"
    r"|blocking\s+database\s+session|clear(?:ing)?\s+the\s+lock)\b",
    re.I,
)

# Uppercase underscore tokens that are safe public identifiers (e.g. module IDs).
_SAFE_PUBLIC_TOKENS = {"MOD_FINANCE", "MOD_INVENTORY", "MOD_SALES", "MOD_PROCUREMENT", "MOD_HR_PAYROLL", "HR_PAYROLL"}


@dataclass
class SanitizedInput:
    clean_subject: str
    clean_description: str
    clean_attachments: str
    combined_text: str
    injection_detected: bool
    injection_matches: list[str]
    pii_masked_count: int


def detect_prompt_injection(text: str) -> tuple[str, list[str]]:
    """Detect and neutralize prompt-injection directives while keeping real problem text."""
    if not text:
        return "", []
    matches: list[str] = []
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        for m in pat.finditer(cleaned):
            matches.append(m.group(0))
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, matches


def mask_pii(text: str) -> tuple[str, int]:
    """Mask common PII tokens (emails, phone numbers, credentials, long account numbers, IPs)."""
    if not text:
        return "", 0
    count = 0

    def _sub(pat: re.Pattern[str], repl: str, s: str) -> str:
        nonlocal count
        s, n = pat.subn(repl, s)
        count += n
        return s

    out = text
    out = _sub(_EMAIL_RE, "[EMAIL]", out)
    out = _sub(_SECRET_KV_RE, r"\1\2[REDACTED]", out)
    out = _sub(_PHONE_RE, "[PHONE]", out)
    out = _sub(_LONG_DIGIT_RE, "[REDACTED_NUM]", out)
    out = _sub(_IPV4_RE, "[IP]", out)
    return out, count


def sanitize_ticket_input(
    subject: str,
    description: str,
    attachments_text: str | None = None,
    enable_pii_masking: bool = True,
) -> SanitizedInput:
    """Sanitize untrusted incoming ticket fields before retrieval and classification."""
    subj_raw = (subject or "").strip()
    desc_raw = (description or "").strip()
    att_raw = (attachments_text or "").strip()

    s_clean, s_inj = detect_prompt_injection(subj_raw)
    d_clean, d_inj = detect_prompt_injection(desc_raw)
    a_clean, a_inj = detect_prompt_injection(att_raw)

    pii_count = 0
    if enable_pii_masking:
        s_clean, c1 = mask_pii(s_clean)
        d_clean, c2 = mask_pii(d_clean)
        a_clean, c3 = mask_pii(a_clean)
        pii_count = c1 + c2 + c3

    all_inj = s_inj + d_inj + a_inj
    parts = [p for p in (s_clean, d_clean, a_clean) if p]
    return SanitizedInput(
        clean_subject=s_clean,
        clean_description=d_clean,
        clean_attachments=a_clean,
        combined_text="\n".join(parts),
        injection_detected=bool(all_inj),
        injection_matches=all_inj[:10],
        pii_masked_count=pii_count,
    )


def split_public_and_technical(solution_text: str) -> tuple[str, str]:
    """Split a past ticket solution into public-safe context and developer-only instructions."""
    if not solution_text:
        return "", ""
    m = _DEV_ONLY_MARKER_RE.search(solution_text)
    if not m:
        return solution_text.strip(), ""
    public_part = solution_text[: m.start()].strip()
    rest = solution_text[m.end() :].strip()
    # Keep only the first sentence (or sentences with technical terms) as technical;
    # trailing user guidance sentence ("Ask stores to pause...") stays public if safe.
    sentences = re.split(r"(?<=[.!?])\s+", rest)
    tech_sents: list[str] = []
    tail_public: list[str] = []
    for i, sent in enumerate(sentences):
        if i == 0 or contains_technical_details(sent):
            tech_sents.append(sent)
        else:
            tail_public.append(sent)
    combined_public = " ".join(p for p in [public_part, " ".join(tail_public)] if p).strip()
    return combined_public, " ".join(tech_sents).strip()


def contains_technical_details(text: str) -> bool:
    """Return True if text appears to contain developer-only technical identifiers or instructions."""
    if not text:
        return False
    if _HOTFIX_RE.search(text):
        return True
    if _INTERNAL_SERVICE_RE.search(text):
        return True
    if _DEV_ONLY_MARKER_RE.search(text):
        return True
    if _TECH_ACTION_RE.search(text):
        return True
    for m in _INTERNAL_IDENT_RE.finditer(text):
        tok = m.group(0)
        if tok not in _SAFE_PUBLIC_TOKENS:
            return True
    return False


def sanitize_public_text(text: str | None, fallback: str = "") -> str:
    """Hard guard: strip/redact any developer-fix details from public-facing text."""
    if not text:
        return fallback
    out = _DEV_ONLY_MARKER_RE.sub("", text)
    out = _HOTFIX_RE.sub("[internal patch]", out)
    out = _INTERNAL_SERVICE_RE.sub("[internal service]", out)
    out = _TECH_ACTION_RE.sub("[technical action]", out)

    def _replace_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok if tok in _SAFE_PUBLIC_TOKENS else "[internal component]"

    out = _INTERNAL_IDENT_RE.sub(_replace_ident, out)
    out = re.sub(r"\s+", " ", out).strip()
    if not out or out in ("[internal patch]", "[internal service]", "[technical action]", "[internal component]"):
        return fallback
    if contains_technical_details(out):
        return fallback
    return out
