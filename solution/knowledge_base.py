"""Knowledge base loader: parses past_tickets.json and data/modules/*.txt into structured records."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import (
    extract_error_codes,
    extract_hotfixes,
    extract_internal_objects,
    extract_services,
    infer_module_from_error_code,
    tokenize,
)
from .safety import split_public_and_technical

VALID_MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")

MODULE_FILE_TO_ID = {
    "finance": "MOD-FINANCE",
    "inventory": "MOD-INVENTORY",
    "sales": "MOD-SALES",
    "procurement": "MOD-PROCUREMENT",
    "hr_payroll": "MOD-HR_PAYROLL",
}

# General domain vocabulary anchors used ONLY to repair noisy portal `module` labels
# when indexing past tickets and as a fallback signal during classification.
MODULE_LEXICON: dict[str, set[str]] = {
    "finance": {
        "bill", "bills", "cash", "book", "bank", "payment", "payments", "paid",
        "trial", "balance", "month", "close", "closing", "reconcile", "matching",
        "foreign", "money", "petty", "voucher", "expense", "claim", "controller",
        "account", "accounting", "statement", "ledger", "finance", "cancelled",
        "voided", "spreadsheet", "export", "cashbook", "rounding",
    },
    "inventory": {
        "stock", "shelf", "shelves", "store", "stores", "valuation", "value",
        "batch", "serial", "zeroes", "leading", "use-by", "expired", "expiry",
        "disposal", "quality", "hold", "reservation", "reserved", "count",
        "carton", "cartons", "box", "boxes", "transfer", "tool", "loan", "pallet",
        "label", "labels", "picking", "crate", "crates", "inventory", "issue",
        "receiving", "negative", "goods",
    },
    "sales": {
        "customer", "customers", "client", "credit", "limit", "delivery", "sales",
        "price", "pricing", "rate", "discount", "quote", "quotes", "einv",
        "einvoice", "government", "invoice", "coupon", "coupons", "offer",
        "language", "warehouse", "message", "picking", "copy", "return",
        "returns", "order", "orders", "destination", "address", "salesperson",
        "half", "fraction", "fractional", "billing", "region", "webshop",
    },
    "procurement": {
        "supplier", "suppliers", "vendor", "buyer", "buyers", "buying", "purchase",
        "procurement", "po", "requisition", "receipt", "received", "surplus",
        "extra", "tolerance", "catalogue", "catalog", "mapping", "part", "parts",
        "approver", "approval", "rfq", "sample", "declined", "departed", "email",
        "order", "amend", "accepted",
    },
    "hr_payroll": {
        "employee", "employees", "staff", "hr", "payroll", "pay", "salary",
        "wages", "payslip", "payslips", "slip", "slips", "leave", "attendance",
        "absent", "clock", "joining", "plan", "cut-off", "cutoff", "bank",
        "department", "directory", "badge", "emergency", "contact", "contract",
        "branding", "logo", "first-month", "days", "timesheet",
    },
}


@dataclass
class KBDocument:
    """One retrievable unit in the knowledge base (either a past ticket or a module-note chunk)."""

    chunk_id: str  # e.g. T-10001 or MOD-FINANCE#bullet-1
    doc_id: str  # official citable ID: T-10001 or MOD-FINANCE
    source_type: str  # "ticket" or "module_note"
    module: str  # inferred module
    raw_module: str | None  # original portal module (may be wrong/None)
    title: str
    search_text: str  # text used for BM25 / TF-IDF matching
    public_text: str  # safe text for public quotes/summaries
    technical_text: str  # developer-only details (empty for non-dev docs)
    root_cause: str
    resolution_steps: list[str] = field(default_factory=list)
    resolved_by_role: str = "support"
    error_codes: list[str] = field(default_factory=list)
    config_keys: list[str] = field(default_factory=list)
    hotfixes: list[str] = field(default_factory=list)
    services: list[str] = field(default_factory=list)
    internal_objects: list[str] = field(default_factory=list)
    is_non_support: bool = False


_NON_SUPPORT_ROOT_RE = re.compile(
    r"\b(?:new\s+(?:dashboard|shop\s+connection|feature|report|screen)"
    r"|data\s+migration\s+project|commercial\s+quotation"
    r"|payroll\s+training|training\s+request|vpn\s+connection"
    r"|wrong\s+keyboard\s+layout|outside\s+erp\s+support"
    r"|project\s+request|project\s+team)\b",
    re.I,
)


def infer_ticket_module(
    subject: str,
    description: str,
    root_cause: str = "",
    solution: str = "",
    error_codes: list[str] | None = None,
    portal_module: str | None = None,
) -> str:
    """Infer true ERP module from error codes and text, treating portal_module only as a weak hint."""
    codes = error_codes or extract_error_codes(f"{subject} {description}")
    for c in codes:
        m = infer_module_from_error_code(c)
        if m:
            return m

    combined = f"{subject} {description} {root_cause} {solution}"
    if _NON_SUPPORT_ROOT_RE.search(combined) and not any(
        k in combined.lower() for k in ("coupon", "webshop", "payroll training")
    ):
        return "other"

    toks = tokenize(combined, expand_synonyms=False, drop_stopwords=True)
    scores: dict[str, float] = {m: 0.0 for m in MODULE_LEXICON}
    for tok in toks:
        for mod, lex in MODULE_LEXICON.items():
            if tok in lex:
                # Extra weight for strongly module-specific nouns
                scores[mod] += 1.0

    # Mild disambiguating phrases for overlapping terms (e.g., "bank" in finance vs hr_payroll)
    lower = combined.lower()
    if any(p in lower for p in ("bank file", "pay date", "pay run", "payslip", "pay plan", "approved run")):
        scores["hr_payroll"] += 3.0
    if any(p in lower for p in ("cash book", "trial balance", "petty cash", "supplier bill", "bank statement", "bank matching", "month close", "bank upload")):
        scores["finance"] += 3.0
    if any(p in lower for p in ("purchase order", "goods receipt", "supplier catalogue", "supplier record", "supplier part", "quote request", "buying request", "requisition", "order email")):
        scores["procurement"] += 3.0
    if any(p in lower for p in ("credit check", "credit limit", "price list", "delivery address", "document language", "show discount", "customer statement", "customer bill", "sales order", "order number", "picking copy", "customer copy")):
        scores["sales"] += 3.0
    if any(p in lower for p in ("stock value", "quality hold", "use-by", "tool loan", "shelf label", "count unit", "count screen", "store total", "free stock", "stock reservation", "pallet label", "serial number", "serial column")):
        scores["inventory"] += 3.0

    best_mod, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 2.0:
        if any(p in lower for p in ("portal", "time zone", "utc", "default company", "audit history", "scheduled export", "timed export")):
            return "other"
        if portal_module in VALID_MODULES:
            return portal_module
        return "other"

    # Very weak tie-breaker using portal_module if top two are close
    if portal_module in scores and abs(scores[portal_module] - best_score) <= 0.5:
        return portal_module
    return best_mod


def load_past_tickets(tickets_path: Path) -> list[KBDocument]:
    """Load and parse past_tickets.json into KBDocument objects."""
    raw = json.loads(tickets_path.read_text(encoding="utf-8"))
    docs: list[KBDocument] = []
    for item in sorted(raw, key=lambda x: x["ticket_id"]):
        tid = item["ticket_id"]
        subject = item.get("subject", "") or ""
        description = item.get("description", "") or ""
        attachments = item.get("attachments_text") or ""
        root_cause = item.get("root_cause", "") or ""
        solution = item.get("solution", "") or ""
        steps = list(item.get("resolution_steps") or [])
        role = item.get("resolved_by_role", "support") or "support"
        err_codes = [c.upper() for c in (item.get("error_codes") or [])]
        for c in extract_error_codes(f"{subject} {description} {attachments}"):
            if c not in err_codes:
                err_codes.append(c)
        config_keys = list(item.get("config_keys") or [])
        raw_mod = item.get("module")
        inferred_mod = infer_ticket_module(
            subject, description, root_cause, solution, err_codes, raw_mod
        )

        pub_sol, tech_sol = split_public_and_technical(solution)
        if role == "developer" and not tech_sol:
            tech_sol = solution
            pub_sol = f"Known technical issue: {root_cause}" if root_cause else "Escalated to the technical team."

        is_non_support = bool(_NON_SUPPORT_ROOT_RE.search(f"{root_cause} {solution}"))

        hotfixes = extract_hotfixes(f"{solution} {' '.join(steps)}")
        services = extract_services(f"{solution} {' '.join(steps)}")
        internal_objs = extract_internal_objects(f"{solution} {' '.join(steps)}")

        # Searchable text emphasizes symptom + root cause + error codes + public steps
        search_parts = [
            subject,
            subject,  # gentle title boost
            description,
            attachments,
            root_cause,
            pub_sol,
            " ".join(err_codes),
            " ".join(config_keys),
        ]
        if role != "developer":
            search_parts.append(" ".join(steps))
        search_text = " ".join(p for p in search_parts if p).strip()

        docs.append(
            KBDocument(
                chunk_id=tid,
                doc_id=tid,
                source_type="ticket",
                module=inferred_mod,
                raw_module=raw_mod,
                title=subject,
                search_text=search_text,
                public_text=pub_sol,
                technical_text=tech_sol,
                root_cause=root_cause,
                resolution_steps=steps,
                resolved_by_role=role,
                error_codes=err_codes,
                config_keys=config_keys,
                hotfixes=hotfixes,
                services=services,
                internal_objects=internal_objs,
                is_non_support=is_non_support,
            )
        )
    return docs


def load_module_notes(modules_dir: Path) -> list[KBDocument]:
    """Load data/modules/*.txt and chunk into granular flow paragraphs + bullet items."""
    docs: list[KBDocument] = []
    if not modules_dir.exists():
        return docs

    for path in sorted(modules_dir.glob("*.txt")):
        mod_name = path.stem.lower()
        doc_id = MODULE_FILE_TO_ID.get(mod_name, f"MOD-{mod_name.upper()}")
        raw_text = path.read_text(encoding="utf-8")
        lines = [line.strip() for line in raw_text.splitlines()]

        bullet_idx = 0
        para_idx = 0
        current_para: list[str] = []

        def _flush_para() -> None:
            nonlocal para_idx, current_para
            text = " ".join(current_para).strip()
            current_para = []
            if len(text.split()) < 6:
                return
            # Skip generic header/footer lines
            low = text.lower()
            if low.startswith(("problems we keep seeing", "common calls", "usual small fixes")):
                return
            para_idx += 1
            docs.append(
                KBDocument(
                    chunk_id=f"{doc_id}#para-{para_idx}",
                    doc_id=doc_id,
                    source_type="module_note",
                    module=mod_name,
                    raw_module=mod_name,
                    title=f"{mod_name} overview {para_idx}",
                    search_text=text,
                    public_text=text,
                    technical_text="",
                    root_cause="",
                    resolution_steps=[text],
                    resolved_by_role="support",
                )
            )

        for line in lines:
            if not line:
                _flush_para()
                continue
            if line.startswith("- "):
                _flush_para()
                bullet_idx += 1
                btext = line[2:].strip()
                # Split "symptom: action" cleanly when present
                if ":" in btext:
                    symptom, action = btext.split(":", 1)
                    title = symptom.strip()
                    action_text = action.strip()
                    steps = [s.strip() for s in re.split(r";\s+", action_text) if s.strip()]
                else:
                    title = f"{mod_name} tip {bullet_idx}"
                    steps = [btext]
                docs.append(
                    KBDocument(
                        chunk_id=f"{doc_id}#bullet-{bullet_idx}",
                        doc_id=doc_id,
                        source_type="module_note",
                        module=mod_name,
                        raw_module=mod_name,
                        title=title,
                        search_text=f"{title} {title} {btext}",
                        public_text=btext,
                        technical_text="",
                        root_cause=title,
                        resolution_steps=steps,
                        resolved_by_role="support",
                    )
                )
            else:
                if line.lower().endswith(":") and any(
                    k in line.lower() for k in ("common calls", "problems we keep seeing", "usual small fixes")
                ):
                    _flush_para()
                    continue
                current_para.append(line)
        _flush_para()

    return docs


def load_full_kb(tickets_path: Path, modules_dir: Path) -> list[KBDocument]:
    """Load both past tickets and chunked module notes."""
    return load_past_tickets(tickets_path) + load_module_notes(modules_dir)
