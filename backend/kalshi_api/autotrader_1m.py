"""
1-MINUTE track: auto-trading bot. Same schedule, rule and size as autotrader.py (every 15 minutes 12:30-3:30 PM ET,
YES on the top bucket + NO on every other live bucket, CONTRACTS_PER_TRADE per leg), so the only difference
between the two bots is the weather data behind the forecast.

  * trades the 1-minute paper account (paper_1m), logs cycles in AutoTradeRun1m;
  * alerts go to the same Telegram / email channels, tagged [1-MIN], and can be switched off from the UI
    (OneMinuteBotConfig.alerts_enabled). Paper only: nothing here sends real orders.
"""
import json
import threading
import time
from datetime import datetime

from django.db import IntegrityError, close_old_connections

from .autotrader import (CONTRACTS_PER_TRADE, ET, INTERVAL_MINUTES, MAX_FORECAST_AGE_SEC, SETTLE_EVERY_SEC,
                         WINDOW_END, WINDOW_START, _forecast_age_sec, all_legs, current_slot, next_slot, slot_key,
                         window_open)
from .models import AutoTradeRun1m
from .notifier import channels_status, format_edge_alert, notify_all
from .paper import PaperTradeError, parse_order
from .paper_1m import get_account, get_config, place_order, settle_positions

LOOP_SLEEP_SEC = 20
ALERT_TAG = "[1-MIN]"

_lock = threading.Lock()
_started = False


def get_status() -> dict:
    now = datetime.now(ET)
    return {
        "enabled": get_account().auto_enabled,
        "window_open": window_open(now),
        "now": now.isoformat(),
        "next_run_at": next_slot(now).isoformat(),
        "contracts_per_trade": CONTRACTS_PER_TRADE,
        "interval_minutes": INTERVAL_MINUTES,
        "window": f"{WINDOW_START[0]}:{WINDOW_START[1]:02d} – {WINDOW_END[0]}:{WINDOW_END[1]:02d} ET",
        "alerts": channels_status(),
        "alerts_enabled": get_config().alerts_enabled,
    }


def run_cycle(key: str):
    try:
        run = AutoTradeRun1m.objects.create(slot=key, status="running")
    except IntegrityError:
        return None

    def finish(status, message, mean=None, trades=0):
        run.status, run.message, run.forecast_mean, run.trades_count = status, message, mean, trades
        run.save()
        line = f"[autotrader-1m] {key} {status}: {message}"
        try:
            print(line)
        except UnicodeEncodeError:              # a non-UTF-8 console (Windows) must never fail a cycle
            print(line.encode("ascii", "replace").decode())
        return run

    try:
        from .algorithm_1m import get_recommendation_now
        from .client import KalshiClientError, get_miami_temperature_payload
        from .forecast_1m import get_cache

        age = _forecast_age_sec(get_cache().get("last_run_at"))
        if age is None:
            return finish("skipped", "No 1-minute model forecast available yet.")
        if age > MAX_FORECAST_AGE_SEC:
            return finish("skipped", f"1-minute model forecast is stale ({int(age // 60)} min old).")
        try:
            payload = get_miami_temperature_payload(include_orderbook=False)
        except KalshiClientError as exc:
            return finish("error", f"Could not load Kalshi markets: {exc}")

        rec = get_recommendation_now(payload["markets"])
        mean = rec.get("mean")
        if rec["status"] != "ready":
            return finish("skipped", rec["reason"], mean)
        legs = all_legs(rec)
        if not legs:
            return finish("skipped", rec["reason"], mean)

        account = get_account()
        bought, notes = [], []
        if account.auto_enabled:
            for leg in legs:
                try:
                    place_order(parse_order(json.dumps({
                        "action": "buy", "side": leg["side"], "market_ticker": leg["ticker"],
                        "market_label": leg["label"], "price_cents": leg["price_cents"],
                        "contracts": min(CONTRACTS_PER_TRADE, leg.get("contracts", CONTRACTS_PER_TRADE)),
                        "model_prob": leg.get("model_prob"), "kalshi_prob": leg.get("kalshi_prob"),
                    }).encode()))
                    bought.append(leg)
                except PaperTradeError as exc:
                    notes.append(f"{leg['side'].upper()} {leg['label']}: {exc}")

        if get_config().alerts_enabled:
            slot_time = datetime.strptime(key, "%Y-%m-%dT%H:%M").strftime("%I:%M %p").lstrip("0")
            paper_note = "1-minute paper account: " + (
                f"bought {len(bought)} of {len(legs)} trades ({CONTRACTS_PER_TRADE} contracts each, marked ★)."
                if bought else "no paper trade.")
            subject, body = format_edge_alert(legs, slot_time, mean, CONTRACTS_PER_TRADE, traded=bought,
                                              paper_note=paper_note)
            subject = f"{ALERT_TAG} {subject}"
            body = f"{ALERT_TAG} Forecast from Synoptic 1-minute data.\n\n{body}"
            for result in notify_all(subject, body):
                if not result["ok"]:
                    notes.append(f"{result['channel']} alert failed: {result['detail']}")

        message = f"{rec['reason']} → paper bought {len(bought)} of {len(legs)}" + (
            " — " + "; ".join(notes) if notes else "")
        return finish("traded" if bought else "error", message, mean, len(bought))
    except Exception as exc:
        return finish("error", f"{type(exc).__name__}: {exc}")


def tick(now: datetime = None):
    now = now or datetime.now(ET)
    if not get_account().auto_enabled:
        return
    slot = current_slot(now)
    if slot is not None:
        run_cycle(slot_key(slot))


def _loop():
    time.sleep(50)
    last_settle = 0.0
    while True:
        try:
            close_old_connections()
            tick()
            if time.time() - last_settle >= SETTLE_EVERY_SEC:
                last_settle = time.time()
                n = settle_positions()
                if n:
                    print(f"[autotrader-1m] settled {n} position(s)")
        except Exception as exc:
            print(f"[autotrader-1m] loop error ({type(exc).__name__}: {exc})")
        finally:
            close_old_connections()
        time.sleep(LOOP_SLEEP_SEC)


def start():
    """Call once at Django startup. Runs only when the 1-minute track is enabled."""
    global _started
    from .forecast_1m import enabled
    if not enabled():
        return
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_loop, daemon=True, name="autotrader-1m").start()
