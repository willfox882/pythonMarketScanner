"""SEC EDGAR Form 4 insider transaction parser and scorer.

Fetches Form 4 filings from EDGAR, normalizes buy/sell amounts by float shares,
clusters open-market transactions by insider type, and produces a deterministic
insider_score in [0, 100].

Score semantics:
    50 = no signal (no filings or perfectly balanced buys/sells)
    >50 = net insider buying (higher = stronger)
    <50 = net insider selling (lower = stronger)

Only open-market purchases (P) and sales (S) affect the score; grants (A),
dispositions (D/F), and option exercises (M) are parsed and returned as events
but excluded from scoring and clustering.
"""
from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

import requests

log = logging.getLogger(__name__)

# ── Insider type labels ──────────────────────────────────────────────────────
_TYPE_OFFICER  = "officer"
_TYPE_DIRECTOR = "director"
_TYPE_10PCT    = "10pct_owner"
_TYPE_OTHER    = "other"

# ── Scoring weights by insider type (open-market buys) ──────────────────────
_BUY_WEIGHTS: dict[str, float] = {
    _TYPE_OFFICER:  1.00,
    _TYPE_DIRECTOR: 0.70,
    _TYPE_10PCT:    0.40,
    _TYPE_OTHER:    0.20,
}
# Sells count at half-strength (could be liquidity-driven)
_SELL_FACTOR = 0.50

# tanh scale: controls how sensitive the score is to normalized share volume.
# At SCORE_SCALE=500, a weighted-normalized net of 0.002 → score ≈ 88.
_SCORE_SCALE = 500.0

# ── Transaction code classification ─────────────────────────────────────────
_BUY_CODES     = frozenset({"P"})        # open-market purchase
_SELL_CODES    = frozenset({"S"})        # open-market sale
_GRANT_CODES   = frozenset({"A", "M"})  # award / option exercise
_DISPOSE_CODES = frozenset({"D", "F"})  # disposition / tax withholding

# ── EDGAR endpoints ──────────────────────────────────────────────────────────
_EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_EDGAR_ARCHIVE_URL     = "https://www.sec.gov/Archives/edgar/data"
_EDGAR_TICKERS_URL     = "https://www.sec.gov/files/company_tickers.json"
_HEADERS = {"User-Agent": "swing-scanner research@example.com"}


# ── Dataclasses ──────────────────────────────────────────────────────────────

@dataclass
class InsiderEvent:
    ticker: str
    filer_name: str
    insider_type: str        # officer / director / 10pct_owner / other
    transaction_date: str    # YYYY-MM-DD
    transaction_code: str    # P, S, A, D, F, M, …
    shares: float
    price_per_share: float
    total_value: float
    shares_normalized: float  # shares / float_shares
    direction: str            # buy / sell / grant / dispose / other


@dataclass
class InsiderCluster:
    insider_type: str
    event_count: int
    total_shares: float
    total_value: float
    shares_normalized: float  # total_shares / float_shares
    filers: list[str] = field(default_factory=list)


@dataclass
class Form4Result:
    ticker: str
    float_shares: float
    insider_score: float                      # [0, 100]
    insider_events: list[InsiderEvent]
    buy_clusters: dict[str, InsiderCluster]   # open-market buys by insider_type
    sell_clusters: dict[str, InsiderCluster]  # open-market sells by insider_type


# ── Classification helpers ───────────────────────────────────────────────────

def _classify_direction(code: str) -> str:
    if code in _BUY_CODES:
        return "buy"
    if code in _SELL_CODES:
        return "sell"
    if code in _GRANT_CODES:
        return "grant"
    if code in _DISPOSE_CODES:
        return "dispose"
    return "other"


def _classify_insider_type(is_officer: bool, is_director: bool, is_10pct: bool) -> str:
    if is_officer:
        return _TYPE_OFFICER
    if is_director:
        return _TYPE_DIRECTOR
    if is_10pct:
        return _TYPE_10PCT
    return _TYPE_OTHER


def _parse_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes"}


def _safe_float(val: object, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# ── Core parsing and scoring ─────────────────────────────────────────────────

def parse_filings(
    ticker: str,
    float_shares: float,
    filings: list[dict],
) -> Form4Result:
    """Parse pre-fetched filing dicts and compute insider_score.

    This function is deterministic and does not perform any I/O.

    Args:
        ticker: Equity ticker symbol.
        float_shares: Shares outstanding / float used for normalization.
        filings: List of filing dicts, each with keys:
            filer_name, is_officer, is_director, is_10pct_owner,
            and a list of transactions with keys:
            transaction_date, transaction_code, shares, price_per_share.

    Returns:
        Form4Result with insider_score in [0, 100] and clustered events.
    """
    events: list[InsiderEvent] = []

    for filing in filings:
        filer_name = str(filing.get("filer_name", "Unknown"))
        insider_type = _classify_insider_type(
            _parse_bool(filing.get("is_officer", False)),
            _parse_bool(filing.get("is_director", False)),
            _parse_bool(filing.get("is_10pct_owner", False)),
        )

        for txn in filing.get("transactions", []):
            code = str(txn.get("transaction_code", "")).strip().upper()
            shares = _safe_float(txn.get("shares", 0))
            price = _safe_float(txn.get("price_per_share", 0))
            normalized = shares / float_shares if float_shares > 0 else 0.0

            events.append(InsiderEvent(
                ticker=ticker,
                filer_name=filer_name,
                insider_type=insider_type,
                transaction_date=str(txn.get("transaction_date", "")),
                transaction_code=code,
                shares=shares,
                price_per_share=price,
                total_value=shares * price,
                shares_normalized=normalized,
                direction=_classify_direction(code),
            ))

    buy_clusters, sell_clusters = _build_clusters(events, float_shares)
    score = _compute_score(events)

    return Form4Result(
        ticker=ticker,
        float_shares=float_shares,
        insider_score=score,
        insider_events=events,
        buy_clusters=buy_clusters,
        sell_clusters=sell_clusters,
    )


def _build_clusters(
    events: list[InsiderEvent],
    float_shares: float,
) -> tuple[dict[str, InsiderCluster], dict[str, InsiderCluster]]:
    buy_acc: dict[str, dict] = {}
    sell_acc: dict[str, dict] = {}

    for event in events:
        if event.direction == "buy":
            acc = buy_acc
        elif event.direction == "sell":
            acc = sell_acc
        else:
            continue  # grants/dispositions excluded from clusters

        itype = event.insider_type
        if itype not in acc:
            acc[itype] = {
                "total_shares": 0.0,
                "total_value": 0.0,
                "filers": set(),
                "count": 0,
            }
        acc[itype]["total_shares"] += event.shares
        acc[itype]["total_value"] += event.total_value
        acc[itype]["filers"].add(event.filer_name)
        acc[itype]["count"] += 1

    def _to_clusters(acc: dict) -> dict[str, InsiderCluster]:
        return {
            itype: InsiderCluster(
                insider_type=itype,
                event_count=data["count"],
                total_shares=data["total_shares"],
                total_value=data["total_value"],
                shares_normalized=(
                    data["total_shares"] / float_shares if float_shares > 0 else 0.0
                ),
                filers=sorted(data["filers"]),
            )
            for itype, data in acc.items()
        }

    return _to_clusters(buy_acc), _to_clusters(sell_acc)


def _compute_score(events: list[InsiderEvent]) -> float:
    """Weighted tanh score from open-market buys and sells only."""
    weighted_net = 0.0
    for event in events:
        weight = _BUY_WEIGHTS.get(event.insider_type, _BUY_WEIGHTS[_TYPE_OTHER])
        if event.direction == "buy":
            weighted_net += weight * event.shares_normalized
        elif event.direction == "sell":
            weighted_net -= _SELL_FACTOR * weight * event.shares_normalized

    raw = math.tanh(_SCORE_SCALE * weighted_net)
    return float(max(0.0, min(100.0, 50.0 + 50.0 * raw)))


# ── EDGAR XML parser ─────────────────────────────────────────────────────────

def _parse_xml_filing(xml_text: str) -> dict:
    """Parse Form 4 XML into a filing dict compatible with parse_filings."""
    root = ET.fromstring(xml_text)

    def _text(parent, path: str) -> str:
        el = parent.find(path)
        if el is None:
            return ""
        val_el = el.find("value")
        text = (val_el.text if val_el is not None else el.text) or ""
        return text.strip()

    owner = root.find(".//reportingOwner")
    filer_name, is_officer, is_director, is_10pct = "", False, False, False

    if owner is not None:
        oid = owner.find("reportingOwnerId")
        if oid is not None:
            filer_name = (oid.findtext("rptOwnerName") or "").strip()
        rel = owner.find("reportingOwnerRelationship")
        if rel is not None:
            is_officer   = _parse_bool(rel.findtext("isOfficer", "0"))
            is_director  = _parse_bool(rel.findtext("isDirector", "0"))
            is_10pct     = _parse_bool(rel.findtext("isTenPercentOwner", "0"))

    transactions = []
    for txn_el in root.findall(".//nonDerivativeTransaction"):
        date = _text(txn_el, "transactionDate")
        coding = txn_el.find("transactionCoding")
        code = (coding.findtext("transactionCode") or "").strip() if coding is not None else ""
        amounts = txn_el.find("transactionAmounts")
        shares, price = 0.0, 0.0
        if amounts is not None:
            shares = _safe_float(_text(amounts, "transactionShares"))
            price  = _safe_float(_text(amounts, "transactionPricePerShare"))
        if code and shares > 0:
            transactions.append({
                "transaction_date": date,
                "transaction_code": code,
                "shares": shares,
                "price_per_share": price,
            })

    return {
        "filer_name": filer_name,
        "is_officer": is_officer,
        "is_director": is_director,
        "is_10pct_owner": is_10pct,
        "transactions": transactions,
    }


# ── EDGAR network fetching ───────────────────────────────────────────────────

def fetch_cik(ticker: str, session: requests.Session) -> Optional[int]:
    """Resolve a ticker symbol to an EDGAR CIK via company_tickers.json."""
    resp = session.get(_EDGAR_TICKERS_URL, headers=_HEADERS, timeout=10)
    resp.raise_for_status()
    upper = ticker.upper()
    for entry in resp.json().values():
        if str(entry.get("ticker", "")).upper() == upper:
            return int(entry["cik_str"])
    return None


def _fetch_float_shares(ticker: str) -> float:
    try:
        import yfinance as yf  # optional at module level to avoid hard dep in tests
        info = yf.Ticker(ticker).info
        return float(info.get("floatShares") or info.get("sharesOutstanding") or 1.0)
    except Exception:
        return 1.0


def fetch_form4(
    ticker: str,
    lookback_days: int = 90,
    float_shares: Optional[float] = None,
    session: Optional[requests.Session] = None,
) -> Form4Result:
    """Fetch and parse recent Form 4 filings for a ticker from EDGAR.

    Args:
        ticker: Equity ticker symbol.
        lookback_days: Days back to search for filings (default 90).
        float_shares: Float/shares-outstanding override; fetched via yfinance if None.
        session: Optional requests.Session; a new session is created if None.

    Returns:
        Form4Result with insider_score in [0, 100] and structured events.
    """
    from datetime import date, timedelta

    sess = session or requests.Session()
    cik = fetch_cik(ticker, sess)

    if cik is None:
        log.warning("form4: CIK not found for %s", ticker)
        return Form4Result(
            ticker=ticker,
            float_shares=float_shares or 1.0,
            insider_score=50.0,
            insider_events=[],
            buy_clusters={},
            sell_clusters={},
        )

    if float_shares is None:
        float_shares = _fetch_float_shares(ticker)

    url = _EDGAR_SUBMISSIONS_URL.format(cik=cik)
    submissions = sess.get(url, headers=_HEADERS, timeout=15).json()

    recent = submissions.get("filings", {}).get("recent", {})
    forms    = recent.get("form", [])
    accnums  = recent.get("accessionNumber", [])
    dates    = recent.get("filingDate", [])
    docs     = recent.get("primaryDocument", [])

    cutoff = (date.today() - timedelta(days=lookback_days)).isoformat()
    filing_dicts: list[dict] = []

    for form, acc, dt, doc in zip(forms, accnums, dates, docs):
        if form != "4":
            continue
        if dt < cutoff:
            break  # submissions are newest-first

        acc_nodash = acc.replace("-", "")
        xml_url = f"{_EDGAR_ARCHIVE_URL}/{cik}/{acc_nodash}/{doc}"
        try:
            xml_text = sess.get(xml_url, headers=_HEADERS, timeout=10).text
            filing_dicts.append(_parse_xml_filing(xml_text))
        except Exception as exc:
            log.warning("form4: failed to fetch %s: %s", xml_url, exc)

    return parse_filings(ticker, float_shares, filing_dicts)
