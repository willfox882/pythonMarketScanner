"""
ui_extensions/watchlist.py — Auto-promote high-conviction tickers to watchlist.

Watchlist is persisted as JSON at `watchlist_path`.  All operations are
deterministic and file-safe (read-modify-write with tmp + rename).

Usage:
    from ui_extensions.watchlist import auto_promote_to_watchlist, load_watchlist
    result = auto_promote_to_watchlist(scores, threshold=70.0)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_DEFAULT_PATH      = "reports/watchlist.json"
_DEFAULT_THRESHOLD = 70.0   # conviction score to auto-promote


def load_watchlist(watchlist_path: str = _DEFAULT_PATH) -> Dict[str, Any]:
    """
    Load the current watchlist from disk.

    Args:
        watchlist_path: Path to the JSON watchlist file.

    Returns:
        {"tickers": [{"ticker": str, "added_at": str, "conviction": float}],
         "threshold": float, "updated_at": str}
        Returns an empty watchlist if the file does not exist.
    """
    p = Path(watchlist_path)
    if not p.exists():
        return {"tickers": [], "threshold": _DEFAULT_THRESHOLD, "updated_at": ""}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        log.warning("Failed to load watchlist: %s; returning empty.", e)
        return {"tickers": [], "threshold": _DEFAULT_THRESHOLD, "updated_at": ""}


def save_watchlist(
    watchlist:      Dict[str, Any],
    watchlist_path: str = _DEFAULT_PATH,
) -> None:
    """Persist watchlist to disk (atomic write)."""
    p = Path(watchlist_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(watchlist, indent=2), encoding="utf-8")
    tmp.replace(p)


def auto_promote_to_watchlist(
    scores:          Dict[str, float],
    threshold:       float = _DEFAULT_THRESHOLD,
    existing_tickers: Optional[List[str]] = None,
    watchlist_path:  str = _DEFAULT_PATH,
    persist:         bool = True,
) -> Dict[str, Any]:
    """
    Auto-promote tickers with conviction > threshold to the watchlist.

    Only adds tickers not already on the list.

    Args:
        scores:          {ticker: smoothed_conviction} mapping.
        threshold:       Minimum conviction to promote.
        existing_tickers: Pre-loaded watchlist ticker names (avoids disk read if supplied).
        watchlist_path:  Path to watchlist JSON file.
        persist:         If True, saves the updated watchlist to disk.

    Returns:
        {"promoted": [str], "already_on_list": [str], "below_threshold": [str],
         "watchlist_size": int, "threshold": float}
    """
    if existing_tickers is None:
        wl = load_watchlist(watchlist_path)
        existing_set = {e["ticker"] for e in wl.get("tickers", [])}
    else:
        wl           = {"tickers": [{"ticker": t} for t in existing_tickers],
                        "threshold": threshold, "updated_at": ""}
        existing_set = set(existing_tickers)

    promoted: List[str]    = []
    already:  List[str]    = []
    below:    List[str]    = []
    now = datetime.now(timezone.utc).isoformat()

    for ticker, conviction in sorted(scores.items()):
        if conviction < threshold:
            below.append(ticker)
        elif ticker in existing_set:
            already.append(ticker)
        else:
            promoted.append(ticker)
            wl["tickers"].append({
                "ticker":    ticker,
                "added_at":  now,
                "conviction": round(float(conviction), 2),
            })
            existing_set.add(ticker)

    wl["threshold"]  = threshold
    wl["updated_at"] = now

    if persist and promoted:
        save_watchlist(wl, watchlist_path)

    return {
        "promoted":       promoted,
        "already_on_list": already,
        "below_threshold": below,
        "watchlist_size": len(wl["tickers"]),
        "threshold":      threshold,
    }


def remove_from_watchlist(
    ticker:         str,
    watchlist_path: str = _DEFAULT_PATH,
) -> bool:
    """
    Remove a ticker from the watchlist.

    Args:
        ticker:         Ticker to remove.
        watchlist_path: Path to watchlist JSON file.

    Returns:
        True if the ticker was found and removed, False otherwise.
    """
    wl = load_watchlist(watchlist_path)
    before = len(wl["tickers"])
    wl["tickers"] = [e for e in wl["tickers"] if e.get("ticker") != ticker]
    if len(wl["tickers"]) < before:
        wl["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_watchlist(wl, watchlist_path)
        return True
    return False
