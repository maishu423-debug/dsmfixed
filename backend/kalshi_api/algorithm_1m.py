"""
1-MINUTE track: the same strategy as algorithm.py, run on the 1-minute forecast and temperature state.

The probability math is NOT copied: every pure helper (horizon PDFs, path-high PDF, daily-high PDF, bracket
probability, ensemble stats, known-high bound) is imported from algorithm.py, so both tracks always use the
same model. Only the functions that read module-level state are re-done here, reading the 1-minute track's
state (forecast_1m) instead of the 5-minute one (forecast / price_tracker). Market price velocities are shared
(they are market data, not weather).
"""
from datetime import datetime, timezone

from . import algorithm as A
from .price_tracker import get_all_velocities, nws_round_temp_f


def _cache():
    from .forecast_1m import get_cache
    return get_cache()


def _temp():
    from .forecast_1m import get_temp_snapshot
    return get_temp_snapshot()


def _known_high(temp):
    return A._nws_known_high_f(temp.get("current_f"), temp.get("daily_high_f"))


def analyze_markets(markets: list, temp: dict) -> list:
    """algorithm.analyze_markets with the 1-minute temperature state."""
    from config import fixes

    known = _known_high(temp) or 0
    tickers = [m["ticker"] for m in markets]
    velocities = get_all_velocities(tickers)
    out = []
    for market in markets:
        status = market.get("status", "")
        if status and status not in ("open", "active"):
            continue
        ticker = market["ticker"]
        floor, cap = market.get("floor_strike"), market.get("cap_strike")
        if fixes.FIX_F9 and floor is None and cap is None:
            from .strikes import resolve_strikes
            s = resolve_strikes(market, [t for t in tickers if t != ticker])
            if not s["tradeable"]:
                continue
            floor, cap = s["floor"], s["cap"]
        yes_ask, yes_bid = market.get("yes_ask_cents"), market.get("yes_bid_cents")
        no_ask, no_bid = market.get("no_ask_cents"), market.get("no_bid_cents")
        if yes_ask is None and yes_bid is None:
            continue
        if no_ask is None and yes_bid is not None:
            no_ask = 100 - yes_bid
        is_dead = (
            (cap is not None and known > (float(cap) if floor is not None else float(cap) - 1))
            or (yes_ask is not None and yes_ask <= 3)
        )
        vels = velocities.get(ticker, {})
        out.append({
            "ticker": ticker, "label": market.get("label", ""), "floor": floor, "cap": cap,
            "yes_ask_cents": yes_ask, "yes_bid_cents": yes_bid, "no_ask_cents": no_ask, "no_bid_cents": no_bid,
            "volume": market.get("volume"),
            "yes_velocity": round(vels.get("yes_velocity", 0.0), 3),
            "no_velocity": round(vels.get("no_velocity", 0.0), 3),
            "is_dead": is_dead, "model_prob": None,
        })
    out.sort(key=lambda x: x["is_dead"])
    for i, row in enumerate(out):
        row["rank"] = i + 1
    return out


def get_recommendation(analyses: list, results: dict, temp: dict) -> dict:
    """algorithm.get_recommendation (same rule, same caps) on the 1-minute forecast."""
    from config import fixes
    if fixes.FIX_F10:
        return _f10_recommendation(analyses, results)

    known_hi = _known_high(temp)
    high_pdf = A._compute_daily_high_pdf(A._get_horizon_pdfs(results), known_hi, A._get_path_high_pdf(results))
    has_models = bool(high_pdf)

    def waiting(reason, mean=None):
        return {"status": "waiting", "reason": reason, "mean": mean, "yes_trade": None, "no_trades": []}

    live = [a for a in analyses if not a["is_dead"]]
    for b in live:
        b["model_prob"] = A._bracket_prob(b.get("floor"), b.get("cap"), high_pdf) if has_models else None
    if not live:
        return waiting("All brackets eliminated by daily high.")
    if not has_models:
        return waiting("Waiting for 1-minute model forecasts to load.")

    mean_high = round(sum(t * p for t, p in high_pdf.items()), 2)

    def leg(b, side, price_cents):
        model_p = b["model_prob"] or 0.0
        kalshi_p = price_cents / 100.0 if side == "yes" else 1.0 - price_cents / 100.0
        return {"ticker": b["ticker"], "label": b["label"], "side": side, "price_cents": price_cents,
                "model_prob": model_p, "kalshi_prob": round(kalshi_p, 4)}

    top = max(live, key=lambda b: b["model_prob"] or 0.0)
    yes_trade = None
    yes_ask = top.get("yes_ask_cents")
    if yes_ask and yes_ask <= A.YES_MAX_PRICE_CENTS:
        yes_trade = leg(top, "yes", yes_ask)
    no_trades = [leg(b, "no", b["no_ask_cents"]) for b in live
                 if b["ticker"] != top["ticker"] and b.get("no_ask_cents") and b["no_ask_cents"] <= A.NO_MAX_PRICE_CENTS]

    if yes_trade is None and not no_trades:
        return waiting(
            f"No tradable price: top bucket {top['label']} (model {(top['model_prob'] or 0.0) * 100:.0f}%) "
            f"and the other live buckets have no ask at or below {A.YES_MAX_PRICE_CENTS}¢.", mean_high)
    parts = []
    if yes_trade:
        parts.append(f"YES {yes_trade['label']} (model {yes_trade['model_prob'] * 100:.0f}%)")
    if no_trades:
        parts.append(f"NO x{len(no_trades)}: " + ", ".join(t["label"] for t in no_trades))
    return {"status": "ready", "reason": f"Forecast {mean_high:.1f}°F — " + " | ".join(parts),
            "mean": mean_high, "yes_trade": yes_trade, "no_trades": no_trades}


def _entered_today() -> set:
    """Tickers already bought today by the 1-minute paper account (F10: one entry per market per day)."""
    try:
        from zoneinfo import ZoneInfo

        from .models import PaperTrade
        from .paper_1m import get_account
        today = datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York")).date()
        tag = f"{today:%y}{today.strftime('%b').upper()}{today:%d}"
        return set(PaperTrade.objects.filter(account=get_account(), market_ticker__contains=tag)
                   .values_list("market_ticker", flat=True))
    except Exception:
        return set()


def _f10_recommendation(analyses: list, results: dict) -> dict:
    """algorithm._f10_recommendation with the 1-minute v2 context and the 1-minute paper account."""
    from . import edge_rule, v2_live

    def waiting(reason, mean=None):
        return {"status": "waiting", "reason": reason, "mean": mean, "yes_trade": None, "no_trades": [], "trades": []}

    ctx = (_cache().get("asos_current") or {}).get("v2_ctx")
    if not ctx:
        return waiting("v2 context not available yet (waiting for the 1-minute feed).")
    live = [a for a in analyses if not a["is_dead"]]
    if not live:
        return waiting("All brackets eliminated by daily high.")
    buckets = [{"ticker": a["ticker"], "label": a["label"], "floor": a["floor"], "cap": a["cap"],
                "yes_bid": None if a.get("yes_bid_cents") is None else a["yes_bid_cents"] / 100.0,
                "yes_ask": None if a.get("yes_ask_cents") is None else a["yes_ask_cents"] / 100.0,
                "live": not a["is_dead"], "recent_volume": a.get("recent_volume")} for a in analyses]
    p_model, p_blend, info = v2_live.bucket_probs(
        results, buckets, {**ctx, "issue": v2_live.slot_for(datetime.now(timezone.utc))})
    if p_model is None:
        return waiting(f"Waiting for model forecasts ({info.get('error')}).")
    use = p_blend if p_blend is not None else p_model
    for a, pm, pb in zip(analyses, p_model, use):
        a["model_prob"], a["blend_prob"] = round(pm, 4), round(pb, 4)
    for b, pb in zip(buckets, use):
        b["p_blend"] = pb
    legs = edge_rule.decide(buckets, entered=_entered_today())
    out = []
    for lg in legs:
        price_cents = int(round(lg["price"] * 100))
        a = next(x for x in analyses if x["ticker"] == lg["ticker"])
        out.append({"ticker": lg["ticker"], "label": lg["label"], "side": lg["side"], "price_cents": price_cents,
                    "model_prob": a["model_prob"], "blend_prob": a["blend_prob"],
                    "kalshi_prob": round(price_cents / 100.0 if lg["side"] == "yes" else 1 - price_cents / 100.0, 4),
                    "edge": lg["edge"], "fee": lg["fee"], "contracts": lg["contracts"]})
    mean = info.get("mean")
    if not out:
        return waiting("F10: no bucket clears fee + buffer.", mean)
    return {"status": "ready", "reason": f"F10 edge rule: {len(out)} leg(s)", "mean": mean,
            "yes_trade": next((x for x in out if x["side"] == "yes"), None),
            "no_trades": [x for x in out if x["side"] == "no"], "trades": out}


def ensemble_forecast(results=None) -> dict:
    """Ensemble daily-high summary of the 1-minute track (for the history tab)."""
    if results is None:
        results = _cache().get("results", {})
    temp = _temp()
    return A._compute_ensemble_stats(results, _known_high(temp), temp.get("current_f"))


def _augment_with_t0(temp, results):
    """As in algorithm.get_full_state: the models' T0s count toward the observed high (algorithm copy only)."""
    t0s = []
    for data in results.values():
        if isinstance(data, dict) and "error" not in data and data.get("T0") is not None:
            try:
                t0s.append(float(data["T0"]))
            except (TypeError, ValueError):
                pass
    if t0s:
        return {**temp, "daily_high_f": max([temp.get("daily_high_f") or 0.0, *t0s])}
    return temp


def get_recommendation_now(markets: list) -> dict:
    """What the 1-minute bot would trade right now (used by autotrader_1m). Same inputs as get_full_state."""
    return get_full_state(markets)["recommendation"]


def get_full_state(markets: list, enabled_models=None) -> dict:
    """Same response shape as algorithm.get_full_state, plus a `feed` block describing the 1-minute data."""
    cache = _cache()
    all_results = cache.get("results", {})
    display_temp = _temp()
    temp = _augment_with_t0(display_temp, all_results)
    results = ({k: v for k, v in all_results.items() if k in enabled_models}
               if enabled_models is not None else all_results)

    # Exactly as the 5-minute track: brackets and the recommendation use the feed's temperature state; only the
    # ensemble stats below use the T0-augmented high.
    analyses = analyze_markets(markets, display_temp)
    recommendation = get_recommendation(analyses, results, display_temp)

    models_summary = {}
    for name, data in all_results.items():
        if "error" in data:
            models_summary[name] = {"error": data["error"]}
            continue
        probs, temps = data.get("probs", []), data.get("temps", [])
        models_summary[name] = {
            "T0": data.get("T0"), "mean": data.get("mean"), "std": data.get("std"), "mode": data.get("mode"),
            "mode_prob": round(max(probs), 4) if probs else None, "p10": data.get("p10"), "p90": data.get("p90"),
            "dist": [{"temp": int(t), "prob": round(float(p), 4)} for t, p in zip(temps, probs)],
            "fetched_at": data.get("fetched_at"), "fit_source": data.get("fit_source"),
        }
    ensemble = A._compute_ensemble_stats(results, _known_high(temp), temp.get("current_f"))

    cutoff_h = A.hours_to_cutoff()
    h_rem, m_rem = int(cutoff_h), int((cutoff_h - int(cutoff_h)) * 60)
    recorded = display_temp.get("daily_high_f")
    recorded_high = nws_round_temp_f(recorded) if recorded is not None else None
    raw_high = display_temp.get("daily_high_raw_f")
    display_high = recorded_high if recorded_high is None or raw_high is None else max(recorded_high,
                                                                                        nws_round_temp_f(raw_high))
    loop = cache.get("loop") or {}
    md = cache.get("metadata") or {}
    return {
        "track": "1m",
        "forecast": {"models": models_summary, "ensemble": ensemble, "last_run_at": cache.get("last_run_at"),
                     "running": cache.get("running", False), "loop": loop},
        "temp": {
            "current_f": round(display_temp["current_f"], 1) if display_temp.get("current_f") is not None else None,
            "daily_high_f": recorded_high,
            "daily_high_display_f": display_high,
            "daily_high_raw_f": round(raw_high, 2) if raw_high is not None else None,
            "observed_at": display_temp.get("observed_at"),
        },
        "feed": {
            "enabled": cache.get("enabled"),
            "poll_seconds": cache.get("poll_seconds"),
            "source": md.get("weather_source"),
            "status": md.get("status"),
            "newest_observation": loop.get("newest_observation"),
            "observation_age_seconds": md.get("latest_observation_age_seconds"),
            "receipt_latency_seconds": loop.get("newest_latency_seconds"),
            "last_poll_at": loop.get("last_poll_at"),
            "last_error": loop.get("last_error"),
            "waiting": loop.get("waiting"),
            "last_run_seconds": loop.get("last_run_seconds"),
            "last_run_observation": loop.get("last_run_observation"),
            "runs_today": loop.get("runs_today"),
        },
        "analysis": analyses,
        "recommendation": recommendation,
        "time_to_cutoff": {"hours": round(cutoff_h, 2),
                           "display": f"{h_rem}h {m_rem}m remaining" if cutoff_h > 0 else "Market closed"},
        "models_ready": bool(ensemble),
    }
