"""EDGAR current-filings feed: polling, parsing and filing-text fetch.

Shared by the local producer/consumer and (Phase 5) the Lambda scorer, so both
see filings the same way. Only stdlib + requests; no heavy imports.
"""
from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from zoneinfo import ZoneInfo

USER_AGENT = "Krishaan Somwanshi krishaansomwanshi@gmail.com"  # SEC requires a contact UA
ALLOWED_FORMS = frozenset({"8-K", "8-K/A", "10-Q", "10-Q/A"})
FEED_TYPES = ("8-K", "10-Q")  # EDGAR's type= is a prefix match, hence ALLOWED_FORMS filter
FEED_URL = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type={form}"
            "&company=&dateb=&owner=include&start=0&count=100&output=atom")
SEC_ROOT = "https://www.sec.gov"
ET_TZ = ZoneInfo("America/New_York")
ATOM = "{http://www.w3.org/2005/Atom}"
MAX_DOC_BYTES = 20_000_000  # skip absurd single documents rather than buffer them


class RateLimiter:
    """Token bucket shared by every EDGAR request in the process (SEC cap is 10/s).

    Any 1 s window allows at most burst + rate requests, so burst=1, rate=8 -> <=9/s.
    """

    def __init__(self, rate: float = 8.0, burst: int = 1):
        self.rate, self.capacity = rate, float(burst)
        self.tokens, self.last = float(burst), time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
                self.last = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                wait = (1 - self.tokens) / self.rate
            time.sleep(wait)


LIMITER = RateLimiter()
_session = None


def _http():
    global _session
    if _session is None:
        import requests

        _session = requests.Session()
        _session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    return _session


def get(url: str, retries: int = 3, timeout: float = 20.0) -> bytes:
    """GET with the shared limiter; backs off on 403/429/5xx (SEC throttling)."""
    for attempt in range(retries + 1):
        LIMITER.acquire()
        r = _http().get(url, timeout=timeout)
        if r.status_code == 200:
            return r.content
        if r.status_code in (403, 429) or r.status_code >= 500:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
        r.raise_for_status()
    raise RuntimeError(f"EDGAR gave up after {retries} retries: {url}")


# ---------- feed ----------

_TITLE_RE = re.compile(r"^(?P<form>.+?) - (?P<company>.*) \((?P<cik>\d{10})\) \((?P<role>[^)]*)\)$")


def _to_utc_iso(ts: str) -> str:
    return datetime.fromisoformat(ts).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_feed(xml_bytes: bytes) -> list[dict]:
    """Atom feed -> filing events, allowed forms only, one event per accession.

    The feed repeats a filing once per party (Filer, Subject, ...); keep the
    first, which EDGAR lists as the Filer.
    """
    root = ET.fromstring(xml_bytes)
    events, seen = [], set()
    for entry in root.iter(f"{ATOM}entry"):
        cat = entry.find(f"{ATOM}category")
        form = cat.get("term", "") if cat is not None else ""
        if form not in ALLOWED_FORMS:
            continue
        acc = (entry.findtext(f"{ATOM}id") or "").rsplit("=", 1)[-1]
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", acc) or acc in seen:
            continue
        m = _TITLE_RE.match((entry.findtext(f"{ATOM}title") or "").strip())
        link = entry.find(f"{ATOM}link")
        seen.add(acc)
        events.append({
            "accession": acc,
            "cik": str(int(m["cik"])) if m else "",
            "company": m["company"] if m else "",
            "form": form,
            "filing_index_url": link.get("href") if link is not None else "",
            "feed_updated_ts": _to_utc_iso(entry.findtext(f"{ATOM}updated")),
        })
    return events


def poll_current(form_types=FEED_TYPES) -> list[dict]:
    events, seen = [], set()
    for f in form_types:
        for ev in parse_feed(get(FEED_URL.format(form=f))):
            if ev["accession"] not in seen:
                seen.add(ev["accession"])
                events.append(ev)
    return events


# ---------- filing documents ----------

def parse_acceptance(hdr_text: str) -> datetime:
    """<ACCEPTANCE-DATETIME>YYYYMMDDHHMMSS is US Eastern; return aware UTC."""
    m = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", hdr_text)
    if not m:
        raise ValueError("no ACCEPTANCE-DATETIME in header")
    local = datetime.strptime(m[1], "%Y%m%d%H%M%S").replace(tzinfo=ET_TZ)
    return local.astimezone(timezone.utc)


_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
_HREF_RE = re.compile(r'href="([^"]+)"', re.I)


def parse_index_documents(index_html: str) -> list[dict]:
    """Rows of the 'Document Format Files' table: seq, type, absolute url."""
    table = index_html.split('summary="Document Format Files"', 1)[-1].split("</table>", 1)[0]
    docs = []
    for row in _ROW_RE.findall(table):
        cells = _TD_RE.findall(row)
        if len(cells) < 4:
            continue
        seq = re.sub(r"<[^>]+>|&nbsp;", "", cells[0]).strip()
        href = _HREF_RE.search(cells[2])
        if not seq.isdigit() or not href:
            continue
        path = href[1].replace("/ix?doc=", "")  # inline-XBRL viewer link -> raw document
        docs.append({"seq": int(seq), "type": re.sub(r"<[^>]+>", "", cells[3]).strip(),
                     "url": SEC_ROOT + path if path.startswith("/") else path})
    return docs


def pick_text_documents(docs: list[dict]) -> list[dict]:
    """Primary document (seq 1) + EX-99.* exhibits (8-K press releases live there)."""
    keep = [d for d in docs if d["seq"] == 1 or d["type"].upper().startswith("EX-99")]
    return [d for d in keep if d["url"].lower().endswith((".htm", ".html", ".txt"))]


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "ix:header", "head"}
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK or tag == "td":
            self.parts.append("\n" if tag in self.BLOCK else " ")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    p.close()
    text = "".join(p.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _decode(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("latin-1")


def fetch_filing_text(event: dict) -> tuple[str, datetime]:
    """Return (plain text of primary doc + EX-99 exhibits, accepted_ts UTC)."""
    text, accepted, _ = fetch_filing(event)
    return text, accepted


def fetch_filing(event: dict) -> tuple[str, datetime, str]:
    """(text, accepted_ts UTC, raw .hdr.sgml header); the header carries the 8-K <ITEMS>."""
    index_url = event["filing_index_url"]
    header = _decode(get(index_url.replace("-index.htm", ".hdr.sgml")))
    accepted = parse_acceptance(header)
    docs = pick_text_documents(parse_index_documents(_decode(get(index_url))))
    if not docs:
        raise ValueError(f"no text documents in {index_url}")
    parts = []
    for d in docs:
        body = get(d["url"])
        if len(body) > MAX_DOC_BYTES:
            continue
        raw = _decode(body)
        text = raw if d["url"].lower().endswith(".txt") else html_to_text(raw)
        parts.append(f"<<<{d['type']} {d['url'].rsplit('/', 1)[-1]}>>>\n{text}")
    return "\n\n".join(parts), accepted, header
