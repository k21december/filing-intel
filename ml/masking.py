"""Hide the answer for task (a): 'Item x.xx' headers and official 8-K item titles.

The event-type label comes from EDGAR's items field, and the same codes are
printed in the filing ("Item 2.02 Results of Operations..."). Left in, the model
would just read the label. mask() is idempotent: mask(mask(t)) == mask(t), which
the Phase 2 gate uses to detect an unmasked sample.
"""
import re

ITEM_TITLES = [
    "Entry into a Material Definitive Agreement",
    "Termination of a Material Definitive Agreement",
    "Bankruptcy or Receivership",
    "Mine Safety Reporting of Shutdowns and Patterns of Violations",
    "Material Cybersecurity Incidents",
    "Completion of Acquisition or Disposition of Assets",
    "Results of Operations and Financial Condition",
    "Creation of a Direct Financial Obligation",
    "an Obligation under an Off-Balance Sheet Arrangement",
    "Triggering Events That Accelerate or Increase a Direct Financial Obligation",
    "Costs Associated with Exit or Disposal Activities",
    "Material Impairments",
    "Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard",
    "Transfer of Listing",
    "Unregistered Sales of Equity Securities",
    "Material Modifications? to Rights of Security Holders",
    "Changes? in Registrant'?s Certifying Accountant",
    "Non-Reliance on Previously Issued Financial Statements",
    "Changes? in Control of Registrant",
    "Departure of Directors or Certain Officers",
    "Election of Directors",
    "Appointment of Certain Officers",
    "Compensatory Arrangements of Certain Officers",
    "Amendments? to Articles of Incorporation or Bylaws",
    "Change in Fiscal Year",
    "Temporary Suspension of Trading Under Registrant'?s Employee Benefit Plans",
    "Amendments? to (?:the )?Registrant'?s Code of Ethics",
    "Waiver of a Provision of the Code of Ethics",
    "Change in Shell Company Status",
    "Submission of Matters to a Vote of Security Holders",
    "Shareholder Director Nominations",
    "Regulation FD Disclosure",
    "Other Events",
    "Financial Statements and Exhibits",
]


def _flex(title: str) -> str:
    # any run of whitespace/punctuation between words; curly apostrophes too
    words = re.split(r"[\s\-]+", title.replace("'?", "\x00"))
    return r"[\s\-–—,]+".join(w.replace("\x00", "['’]?") for w in words)


ITEM_RE = re.compile(
    r"\bitems?\b[\s:.\-–—]*"
    r"(?:\d{1,2}\s*\.\s*\d{2}\b(?:\s*\([a-z]\))?[\s,;:.]*(?:(?:and|&)[\s,]*)?)+",
    re.I)
TITLE_RE = re.compile(r"\b(?:" + "|".join(_flex(t) for t in ITEM_TITLES) + r")\b", re.I)


def mask(text: str) -> str:
    text = ITEM_RE.sub("[ITEM] ", text)
    return TITLE_RE.sub("[TITLE]", text)


MAX_CHARS = 6000  # ~1.5k tokens; the tokenizer cuts to 512 on Kaggle


def body_after_cover(main: str) -> str:
    """Drop the 8-K cover page (SEC header, commission file no., checkboxes): start at the first Item header."""
    m = ITEM_RE.search(main or "")
    return main[m.start():] if m else (main or "")


def task_a_text(doc) -> str:
    return mask((body_after_cover(doc["main"]) + "\n\n" + (doc["ex99"] or ""))[:MAX_CHARS * 2])[:MAX_CHARS]


def release_text(doc) -> str:
    """Earnings press release: EX-99.1 if attached, else the 8-K body."""
    return ((doc["ex99"] or "").strip() or body_after_cover(doc["main"]))[:MAX_CHARS]
