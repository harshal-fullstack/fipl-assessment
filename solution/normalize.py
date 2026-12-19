"""Text normalization, error-code extraction, Hinglish normalization, and ERP synonym expansion."""

from __future__ import annotations

import re

# General ERP error code pattern (e.g., FIN-BANK-014, INV-VAL-900, SAL-EINV-401, PRC-GR-055, HR-ATT-206, SYS-EXP-408, SEC-403)
ERROR_CODE_RE = re.compile(r"\b(?:FIN|INV|SAL|PRC|HR|SYS|SEC)(?:-[A-Z]{2,8})*-\d{2,4}\b", re.I)
HOTFIX_RE = re.compile(r"\bHF-\d+(?:\.\d+)*-\d+\b", re.I)
SERVICE_RE = re.compile(
    r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)*-(?:worker|handler|renderer|spooler|refresher)\b", re.I
)
INTERNAL_OBJECT_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")

ERROR_PREFIX_TO_MODULE = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
}

# Common Hinglish -> English ERP support terms
HINGLISH_MAP = {
    "nahi": "not",
    "nhi": "not",
    "na": "not",
    "raha": "",
    "rahi": "",
    "rahe": "",
    "hai": "",
    "hain": "",
    "ho": "",
    "hua": "",
    "hui": "",
    "gaya": "",
    "kar": "",
    "karo": "please",
    "kardo": "please",
    "dikhao": "show",
    "dikha": "showing",
    "dikh": "showing",
    "galat": "wrong",
    "galti": "error",
    "madad": "help",
    "band": "stopped",
    "ruk": "stuck",
    "ruka": "stuck",
    "paisa": "payment",
    "paise": "payment",
    "maal": "goods",
    "tankhwa": "salary",
    "vetan": "salary",
    "chutti": "leave",
    "kharid": "purchase",
    "bech": "sales",
    "bhej": "send",
    "dobara": "again",
    "khali": "empty",
    "purana": "old",
    "purani": "old",
    "naya": "new",
    "nayi": "new",
    "aaj": "today",
    "kal": "yesterday",
    "kaam": "working",
    "mera": "my",
    "meri": "my",
    "humara": "our",
    "hamara": "our",
    "batao": "tell",
    "pata": "know",
    "mein": "in",
    "mai": "in",
    "par": "on",
    "se": "from",
    "ko": "to",
    "aur": "and",
}

# General English / ERP domain synonyms for query expansion (keeps original tokens too).
DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "void": ["cancelled", "cancel"],
    "voided": ["cancelled", "cancel"],
    "cancelled": ["voided", "cancel"],
    "box": ["carton", "pack"],
    "boxes": ["cartons", "carton", "pack"],
    "carton": ["box", "pack"],
    "cartons": ["boxes", "carton", "pack"],
    "pack": ["carton", "box"],
    "shortened": ["dropped", "zeroes", "leading", "zeros"],
    "zero": ["zeroes", "zeros"],
    "zeros": ["zeroes", "starting"],
    "part": ["serial", "item", "product"],
    "parts": ["part", "item", "product", "catalogue"],
    "product": ["part", "item", "catalogue"],
    "sku": ["item", "part", "serial"],
    "beyond": ["past", "expired"],
    "expired": ["use-by", "past", "disposal"],
    "expiry": ["use-by", "expired"],
    "timesheet": ["attendance", "leave"],
    "time": ["attendance"],
    "absent": ["leave", "attendance"],
    "rate": ["price", "list"],
    "rates": ["price", "list"],
    "pricing": ["price", "list"],
    "surplus": ["extra", "too", "many"],
    "excess": ["extra", "surplus"],
    "over": ["extra", "surplus"],
    "client": ["customer"],
    "clients": ["customer", "customers"],
    "vendor": ["supplier"],
    "vendors": ["supplier", "suppliers"],
    "buying": ["procurement", "purchase", "order"],
    "po": ["purchase", "order", "procurement"],
    "so": ["sales", "order"],
    "gr": ["goods", "receipt"],
    "invoice": ["bill"],
    "invoices": ["bill", "bills"],
    "bill": ["invoice"],
    "bills": ["invoice", "invoices"],
    "salary": ["pay", "payroll", "wages"],
    "wage": ["pay", "payroll", "wages"],
    "wages": ["pay", "payroll"],
    "slip": ["payslip"],
    "slips": ["payslip", "payslips"],
    "payslip": ["slip", "pay"],
    "staff": ["employee", "employees"],
    "worker": ["employee"],
    "employees": ["employee", "staff"],
    "recipient": ["email", "contact"],
    "departed": ["left", "old"],
    "resigned": ["left", "old"],
    "former": ["old", "left", "previous"],
    "previous": ["old"],
    "slow": ["delayed", "delay", "timed-out"],
    "delay": ["delayed", "slow"],
    "delayed": ["slow", "timed-out"],
    "double": ["twice", "doubled", "two"],
    "doubled": ["twice", "double", "two"],
    "twice": ["double", "doubled", "two"],
    "two": ["duplicate", "twice"],
    "duplicate": ["twice", "two", "doubled"],
    "blank": ["empty", "missing"],
    "empty": ["blank", "missing"],
    "refuses": ["blocked", "rejected", "fails"],
    "refused": ["blocked", "rejected"],
    "rejects": ["refused", "blocked", "fails"],
    "rejected": ["refused", "blocked"],
    "pdf": ["print", "download", "layout"],
    "download": ["pdf", "print", "export"],
    "workshop": ["training", "course"],
    "seminar": ["training", "workshop"],
    "training": ["workshop", "course"],
    "coupon": ["offer", "feature", "discount"],
    "coupons": ["offer", "feature", "discount"],
    "promo": ["offer", "discount"],
    "offer": ["coupon", "discount"],
    "shelf": ["store", "stock"],
    "shelves": ["shelf", "store", "stock"],
    "warehouse": ["store", "inventory"],
    "stores": ["store", "inventory"],
    "older": ["old", "previous", "last"],
    "earlier": ["old", "previous"],
    "heading": ["header"],
    "header": ["heading"],
    "day": ["date"],
    "days": ["date", "attendance"],
    "numbers": ["number", "totals", "quantity"],
    "count": ["stock", "inventory"],
    "upload": ["import", "file"],
    "import": ["upload", "file"],
    "sheet": ["file", "spreadsheet", "list"],
    "spreadsheet": ["file", "sheet"],
    "cancelled": ["void", "voided", "cancel"],
    "unposted": ["draft", "saved"],
    "draft": ["unposted", "saved"],
    "hides": ["missing", "hidden"],
    "hidden": ["hides", "missing"],
    "missing": ["empty", "blank", "hides"],
    "leave": ["attendance", "absent"],
    "bank": ["payment", "file"],
    "print": ["pdf", "layout", "copy"],
    "copy": ["print", "preview"],
    "quote": ["quotation", "price"],
    "quotation": ["quote", "price"],
    "licence": ["license", "renewal"],
    "license": ["licence", "renewal"],
    "stock": ["inventory", "goods"],
    "goods": ["stock", "item", "delivery"],
    "amount": ["total", "price", "value", "quantity"],
    "totals": ["total", "amount", "balance"],
    "disagree": ["differ", "difference", "mismatch"],
    "difference": ["disagree", "differ", "mismatch"],
    "mismatch": ["disagree", "differ", "difference"],
    "cancelled": ["void", "voided"],
    "moved": ["transfer", "changed"],
    "changed": ["updated", "wrong"],
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "get", "got", "had", "has", "have", "he", "her",
    "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "me", "my", "no", "not", "of", "on", "or", "our", "out", "she", "should", "so",
    "some", "still", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "to", "too", "up", "us", "very", "was", "we", "were",
    "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
    "please", "pls", "plz", "also", "been", "being", "about", "after", "before",
    "again", "even", "ever", "any", "all", "one", "only", "same", "such", "own",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def extract_error_codes(text: str) -> list[str]:
    """Extract normalized uppercase ERP error codes."""
    if not text:
        return []
    seen: list[str] = []
    for m in ERROR_CODE_RE.finditer(text):
        code = m.group(0).upper()
        if code not in seen:
            seen.append(code)
    return seen


def extract_hotfixes(text: str) -> list[str]:
    return sorted({m.group(0).upper() for m in HOTFIX_RE.finditer(text or "")})


def extract_services(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in SERVICE_RE.finditer(text or "")})


def extract_internal_objects(text: str) -> list[str]:
    safe = {"MOD_FINANCE", "MOD_INVENTORY", "MOD_SALES", "MOD_PROCUREMENT", "MOD_HR_PAYROLL", "HR_PAYROLL"}
    return sorted({m.group(0) for m in INTERNAL_OBJECT_RE.finditer(text or "") if m.group(0) not in safe})


def extract_versions(text: str) -> list[str]:
    return sorted({m.group(0) for m in VERSION_RE.finditer(text or "")})


def infer_module_from_error_code(code: str) -> str | None:
    prefix = code.upper().split("-", 1)[0]
    return ERROR_PREFIX_TO_MODULE.get(prefix)


def normalize_hinglish(text: str) -> str:
    """Replace common Hinglish tokens with English equivalents (lowercase)."""
    if not text:
        return ""
    tokens = re.findall(r"[A-Za-z0-9'-]+|[^\w\s]", text.lower())
    out: list[str] = []
    for tok in tokens:
        mapped = HINGLISH_MAP.get(tok)
        if mapped is not None:
            if mapped:
                out.append(mapped)
        else:
            out.append(tok)
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def simple_stem(tok: str) -> str:
    """Very light deterministic suffix stemmer for English ERP terms."""
    if len(tok) <= 4 or "-" in tok or tok.isdigit():
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 6:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 5:
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 5 and tok[-3] in "sxzho":
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
        return tok[:-1]
    return tok


def tokenize(text: str, expand_synonyms: bool = False, drop_stopwords: bool = True) -> list[str]:
    """Normalize, translate Hinglish, optionally expand synonyms, and tokenize."""
    norm = normalize_hinglish(text)
    # Keep error codes as atomic lowercase tokens AND split non-code hyphenated terms
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        is_code = bool(ERROR_CODE_RE.fullmatch(tok))
        if is_code:
            tokens.append(tok.lower())
            continue
        if "-" in tok:
            subparts = [p for p in tok.split("-") if p]
            for p in subparts:
                if not drop_stopwords or p not in STOPWORDS:
                    tokens.append(p)
            tokens.append(tok)
        else:
            if not drop_stopwords or tok not in STOPWORDS:
                tokens.append(tok)
    if expand_synonyms:
        extra: list[str] = []
        # Check bigrams like "time sheet" -> "timesheet"
        raw_lower = norm
        if "time sheet" in raw_lower:
            extra.extend(["timesheet", "attendance"])
        if "use by" in raw_lower or "use-by" in raw_lower:
            extra.extend(["use-by", "expired"])
        if "price list" in raw_lower:
            extra.extend(["price", "rate"])
        if "cash book" in raw_lower:
            extra.extend(["cash", "book"])
        if "bank file" in raw_lower:
            extra.extend(["bank", "file"])
        if "pay date" in raw_lower or "payment day" in raw_lower:
            extra.extend(["pay", "date", "payment"])
        if "print choice" in raw_lower or "print choices" in raw_lower:
            extra.extend(["print", "layout", "language", "discount"])
        for tok in tokens:
            syns = DOMAIN_SYNONYMS.get(tok)
            if syns:
                extra.extend(syns)
        # Preserve order while limiting duplicate flood
        seen_counts: dict[str, int] = {}
        for t in tokens:
            seen_counts[t] = seen_counts.get(t, 0) + 1
        for t in extra:
            if seen_counts.get(t, 0) == 0:
                tokens.append(t)
                seen_counts[t] = 1
    return tokens


def prepare_search_text(text: str, expand_synonyms: bool = True) -> str:
    """Produce normalized text string for TF-IDF / FTS indexing and querying."""
    return " ".join(tokenize(text, expand_synonyms=expand_synonyms, drop_stopwords=True))


def split_clauses(text: str) -> list[str]:
    """Split a potentially multi-issue ticket into individual problem clauses."""
    if not text:
        return []
    # Split on sentence boundaries, semicolons, and newlines
    parts = re.split(r"(?<=[.?!])\s+|;\s+|\n+", text.strip())
    clauses = [p.strip() for p in parts if len(p.strip().split()) >= 3]
    # Also split on "also" / "either" / "and also" when a clause is long
    refined: list[str] = []
    for c in clauses:
        if re.search(r"\b(?:also|additionally|as well as)\b", c, re.I) and len(c.split()) >= 10:
            subs = re.split(r"\b(?:we also|they also|and also|also|additionally)\b", c, flags=re.I)
            subs = [s.strip(" ,.") for s in subs if len(s.strip().split()) >= 3]
            if len(subs) >= 2:
                refined.extend(subs)
                continue
        refined.append(c)
    return refined if refined else [text.strip()]
