# =============================================================================
# news_reader.py — The Fundamental Engine
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Two responsibilities:
#   1. SENTIMENT SCORE — RSS scraping → weighted dict + TextBlob NLP → float score
#   2. RED FOLDER BLOCK — ForexFactory XML calendar → hard BLOCK window around
#      high-impact USD events (±15/5 min). Overrides ALL signals in both strategies.
#
# Permission strings returned by fetch_news():
#   "ALL"   — Trade both directions (default; sentiment score is informational only)
#   "BLOCK" — Hard block; no new trades until event window clears
# =============================================================================

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

import requests
from textblob import TextBlob

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level cache (updated by background thread every NEWS_FETCH_INTERVAL)
# ---------------------------------------------------------------------------
_cache_lock      = threading.Lock()
_last_fetch_time = 0.0          # Unix timestamp of last successful fetch
_news_score      = 0.0          # Current composite sentiment score
_permission      = "ALL"        # Current trading permission string
_headlines       = []           # Last N headlines for UI display


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_news() -> tuple[str, float, list[str]]:
    """
    Returns the cached fundamental state.  The background thread keeps
    this up-to-date every config.NEWS_FETCH_INTERVAL seconds.

    Returns:
        permission  (str)   - "ALL" or "BLOCK"
        news_score  (float) - composite sentiment score
        headlines   (list)  - recent headline strings for UI
    """
    with _cache_lock:
        return _permission, _news_score, list(_headlines)


def start_background_fetcher() -> None:
    """
    Launches a daemon thread that refreshes the cache periodically.
    Call once from main.py during startup.
    """
    t = threading.Thread(target=_fetcher_loop, daemon=True, name="NewsFetcher")
    t.start()
    logger.info("[NewsReader] Background fetcher thread started.")


# ---------------------------------------------------------------------------
# Background fetch loop
# ---------------------------------------------------------------------------

def _fetcher_loop() -> None:
    """Runs forever, sleeping between fetches."""
    # Do an immediate fetch on startup so cache is populated before main loop runs
    _do_fetch()
    while True:
        time.sleep(config.NEWS_FETCH_INTERVAL)
        _do_fetch()


def _do_fetch() -> None:
    """Performs a full fetch cycle and updates the module-level cache."""
    global _last_fetch_time, _news_score, _permission, _headlines

    try:
        headlines = _scrape_rss_headlines()
        score     = _calculate_sentiment_score(headlines)
        perm      = _check_red_folder_block()

        with _cache_lock:
            _last_fetch_time = time.time()
            _news_score      = score
            _permission      = perm
            _headlines       = headlines[: config.UI_NEWS_DISPLAY]

        logger.info(
            f"[NewsReader] Updated — score={score:+.2f} | permission={perm} | "
            f"headlines={len(headlines)}"
        )

    except Exception as exc:
        logger.error(f"[NewsReader] Fetch cycle failed: {exc}", exc_info=True)
        # On error, do NOT change permission — maintain last known state


# ---------------------------------------------------------------------------
# RSS Sentiment
# ---------------------------------------------------------------------------

def _scrape_rss_headlines() -> list[str]:
    """
    Pulls headlines from all feeds defined in config.RSS_FEEDS.
    Returns a flat list of headline strings.
    """
    headlines: list[str] = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; XAUScalper/1.0)"}

    for url in config.RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            root = ElementTree.fromstring(resp.content)

            # Standard RSS 2.0: //channel/item/title
            for item in root.iter("item"):
                title_el = item.find("title")
                if title_el is not None and title_el.text:
                    headlines.append(title_el.text.strip())

        except Exception as exc:
            logger.warning(f"[NewsReader] RSS fetch failed for {url}: {exc}")

    return headlines


def _calculate_sentiment_score(headlines: list[str]) -> float:
    """
    Combines two scoring sources:

    1. Hardcoded Weighted Dictionary (config.SENTIMENT_WEIGHTS):
       Scans each headline for keyword matches. Accumulates weighted scores.
       Higher weight = stronger gold price impact.

    2. TextBlob NLP Polarity:
       Runs sentiment analysis on the concatenated headline text.
       TextBlob returns polarity in [-1, +1]; scaled by 5 to match dict range.

    Final score = sum(dict_hits) + (textblob_polarity * 5)

    Positive = bullish gold sentiment, Negative = bearish gold sentiment.
    """
    if not headlines:
        return 0.0

    combined_text = " ".join(headlines).lower()
    dict_score    = 0.0

    for keyword, weight in config.SENTIMENT_WEIGHTS.items():
        if keyword.lower() in combined_text:
            dict_score += weight
            logger.debug(f"[NewsReader] Keyword hit: '{keyword}' → {weight:+.1f}")

    # TextBlob NLP
    try:
        blob         = TextBlob(combined_text)
        nlp_score    = blob.sentiment.polarity * 5.0   # Scale to comparable range
    except Exception as exc:
        logger.warning(f"[NewsReader] TextBlob failed: {exc}")
        nlp_score = 0.0

    total = dict_score + nlp_score
    logger.debug(f"[NewsReader] dict_score={dict_score:+.2f} | nlp_score={nlp_score:+.2f} | total={total:+.2f}")
    return total


# ---------------------------------------------------------------------------
# ForexFactory Red Folder Calendar
# ---------------------------------------------------------------------------

def _check_red_folder_block() -> str:
    """
    Scrapes the ForexFactory weekly XML calendar and checks whether the
    current UTC time falls within a Red Folder block window for USD events.

    Block window: from (event_time - NEWS_BLOCK_BEFORE_MIN) minutes
                  to   (event_time + NEWS_BLOCK_AFTER_MIN)  minutes

    Returns:
        "BLOCK" if inside a block window, "ALL" otherwise.
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; XAUScalper/1.0)"}
        resp = requests.get(config.FOREXFACTORY_XML, headers=headers, timeout=10)
        resp.raise_for_status()

        root    = ElementTree.fromstring(resp.content)
        now_utc = datetime.now(timezone.utc)

        for event in root.findall("event"):
            # Filter: USD currency, High impact only
            currency_el = event.find("currency")
            impact_el   = event.find("impact")

            if currency_el is None or impact_el is None:
                continue
            if currency_el.text != "USD":
                continue
            if impact_el.text != "High":
                continue

            event_dt = _parse_ff_datetime(event)
            if event_dt is None:
                continue

            block_start = event_dt - timedelta(minutes=config.NEWS_BLOCK_BEFORE_MIN)
            block_end   = event_dt + timedelta(minutes=config.NEWS_BLOCK_AFTER_MIN)

            if block_start <= now_utc <= block_end:
                title_el = event.find("title")
                ev_name  = title_el.text if title_el is not None else "Unknown Event"
                logger.warning(
                    f"[NewsReader] 🚫 RED FOLDER BLOCK ACTIVE: '{ev_name}' at {event_dt.strftime('%H:%M UTC')}. "
                    f"Window: {block_start.strftime('%H:%M')} → {block_end.strftime('%H:%M')}"
                )
                return "BLOCK"

        return "ALL"

    except Exception as exc:
        logger.error(f"[NewsReader] ForexFactory check failed: {exc}", exc_info=True)
        # On calendar failure, allow trading (don't block indefinitely on network issues)
        return "ALL"


def _parse_ff_datetime(event_elem) -> datetime | None:
    """
    ForexFactory XML encodes date and time in separate elements:
        <date>Jan 15, 2025</date>
        <time>8:30am</time>

    Returns a timezone-aware UTC datetime, or None if parsing fails.
    The FF calendar is already in US Eastern; we convert to UTC (+5h EST or +4h EDT).
    Note: For simplicity we use a fixed UTC-5 offset (EST).
    Production upgrade: use pytz or zoneinfo for automatic DST handling.
    """
    try:
        date_el = event_elem.find("date")
        time_el = event_elem.find("time")

        if date_el is None or time_el is None:
            return None

        date_str = (date_el.text or "").strip()
        time_str = (time_el.text or "").strip().lower()

        if not date_str or not time_str or time_str in ("all day", "tentative", ""):
            return None

        # Parse date: "Jan 15, 2025"
        dt_date = datetime.strptime(date_str, "%b %d, %Y")

        # Parse time: "8:30am" or "2:00pm"
        if ":" in time_str:
            dt_time = datetime.strptime(time_str, "%I:%M%p")
        else:
            dt_time = datetime.strptime(time_str, "%I%p")

        # Combine and apply EST offset (UTC-5)
        naive_dt = dt_date.replace(
            hour=dt_time.hour,
            minute=dt_time.minute,
            second=0,
            microsecond=0,
        )
        # EST = UTC - 5 hours  (fixed; upgrade to zoneinfo for DST awareness)
        utc_dt = naive_dt.replace(tzinfo=timezone.utc) + timedelta(hours=5)
        return utc_dt

    except Exception as exc:
        logger.debug(f"[NewsReader] FF datetime parse error: {exc}")
        return None
