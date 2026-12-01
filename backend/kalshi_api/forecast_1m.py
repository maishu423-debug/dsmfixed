"""
1-MINUTE track: forecast runner fed by Synoptic's 1-minute KMIA data (weather/synoptic_client.py).

Runs beside the 5-minute track (forecast.py) and shares nothing mutable with it:
  * its own observation feed, forecast cache, temperature state and history tab;
  * the SAME model scripts (modelscripts/*.py), unedited, fed through the same AW_SHARED_DATA JSON shape;
  * it never writes the 5-minute track's state (price_tracker temps, forecast cache, nws floor decision display).

Cadence: Synoptic is polled every ONE_MIN_POLL_SECONDS (default 60). Whenever a NEWER observation has arrived
and no run is in progress, the models run on it. A run takes a couple of minutes, so new minutes that arrive
during a run are coalesced: the next run uses the newest one.

Calibration: the fitted v2 parameters were tuned on 5-minute features. So the calibrated v2 context (hf_c_max,
n_at_max, hours_since_max, drop_from_max_c, ...) is built from the :x0/:x5 minutes only, while the current
temperature, today's high and the covariate trends use EVERY minute (that is where the 1-minute data is fresher).
Set ONE_MIN_V2_CTX_ALL_MINUTES=true to build the v2 context from every minute instead (uncalibrated experiment).
"""
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from weather import synoptic_client
from weather.asos_resolution import lower_bound_whole_f

POLL_SECONDS = max(15, int(os.getenv("ONE_MIN_POLL_SECONDS", "60")))
STARTUP_DELAY = 40
MIAMI_TZ = ZoneInfo("America/New_York")

_lock = threading.Lock()
_started = False
_feed = None
_state = {
    "started": False,
    "running": False,
    "results": {},
    "last_run_at": None,            # naive-UTC ISO like forecast.py (autotrader age checks use the same parser)
    "last_run_seconds": None,
    "last_run_observation": None,   # observation time the last run used
    "asos_current": None,
    "metadata": None,               # shared-input metadata of the last poll
    "last_poll_at": None,
    "last_error": None,
    "waiting": None,                # {"reason", "since"} while the 1-minute feed is unavailable
    "newest_observation": None,
    "newest_latency_seconds": None,
    "runs_today": 0,
    "runs_date": None,
}
# 1-minute track temperature state (the 5-minute track keeps its own in price_tracker)
_temp = {"current_f": None, "daily_high_f": None, "daily_high_raw_f": None, "date": None, "observed_at": None}


def enabled():
    flag = (os.environ.get("ONE_MIN_ENABLED") or "true").strip().lower() in {"1", "true", "yes", "on"}
    return flag and synoptic_client.configured()


def _get_feed():
    global _feed
    with _lock:
        if _feed is None:
            _feed = synoptic_client.SynopticFeed()
        return _feed


# ── temperature state ─────────────────────────────────────────────────────────

def _update_temp(t0_f, known_high_f, raw_high_f, observed_at):
    today = datetime.now(MIAMI_TZ).date().isoformat()
    with _lock:
        if _temp["date"] != today:
            _temp.update(date=today, daily_high_f=None, daily_high_raw_f=None)
        if t0_f is not None:
            _temp["current_f"] = float(t0_f)
            _temp["observed_at"] = observed_at
            lb = lower_bound_whole_f(t0_f)
            if lb is not None and (_temp["daily_high_f"] is None or lb > _temp["daily_high_f"]):
                _temp["daily_high_f"] = float(lb)
            if _temp["daily_high_raw_f"] is None or float(t0_f) > _temp["daily_high_raw_f"]:
                _temp["daily_high_raw_f"] = float(t0_f)
        if known_high_f is not None and (_temp["daily_high_f"] is None or known_high_f > _temp["daily_high_f"]):
            _temp["daily_high_f"] = float(known_high_f)
        if raw_high_f is not None and (_temp["daily_high_raw_f"] is None or raw_high_f > _temp["daily_high_raw_f"]):
            _temp["daily_high_raw_f"] = float(raw_high_f)


def get_temp_snapshot():
    with _lock:
        return dict(_temp)


# ── known high without disturbing the 5-minute track's display state ──────────

def _resolve_known_high(high_f, hf_obs):
    """nws.resolve_known_high_detail() records its decision for the 5-minute DSM card; keep that untouched."""
    from . import nws
    with nws._decision_lock:
        saved = dict(nws._decision)
    try:
        return nws.resolve_known_high_detail(high_f, hf_obs=hf_obs)
    finally:
        with nws._decision_lock:
            nws._decision.clear()
            nws._decision.update(saved)


# ── shared model input from 1-minute observations ─────────────────────────────

def _is_5min(o):
    from weather.asos_parser import parse_utc
    return parse_utc(o["observed_at"]).minute % 5 == 0


def build_shared(observations, info, now):
    """
    -> (shared dict for the model scripts or None, metadata). Same shape as forecast._fetch_hfmetar_shared().
    """
    from config import fixes
    from weather.asos_nowcast import STATUS_UNAVAILABLE, build_future_features, build_shared_input
    from weather.asos_parser import parse_utc

    from .forecast import _wind_block

    shared = build_shared_input(observations, info, now=now)
    md = shared["metadata"]
    md["source"] = synoptic_client.SOURCE_ID
    md["weather_source"] = synoptic_client.SOURCE_LABEL
    cur = shared.get("current")
    if md["status"] == STATUS_UNAVAILABLE or not cur:
        return None, md

    obs_dt = parse_utc(cur["observed_at"])

    def _num(x):
        return None if x is None else float(x)

    pressure_hpa = _num(cur.get("pressure_hpa"))
    curr_raw = {
        "EpochTime": int(obs_dt.timestamp()),
        "Temperature": {"Imperial": {"Value": float(cur["temp_f"])}},
        "CloudCover": None if cur.get("cloud_fraction") is None else float(cur["cloud_fraction"]) * 100.0,
        "RelativeHumidity": None if cur.get("relative_humidity") is None else float(cur["relative_humidity"]) * 100.0,
        "Wind": _wind_block(_num(cur.get("wind_speed_mph")), _num(cur.get("wind_dir_deg")), imperial=True),
        "Pressure": {"Imperial": {"Value": None if pressure_hpa is None else pressure_hpa / 33.8639}},
        "UVIndex": 0.0,
    }

    obs_all = sorted(shared.get("recent_observations") or [], key=lambda o: o["observed_at"])
    steps = [60, 120, 180, 240, 300, 360] + ([420, 480] if fixes.FIX_F5 else [])
    fore_raw = []
    for row in build_future_features(obs_all, now, steps=steps):
        rh, cc = row.get("relative_humidity"), row.get("cloud_fraction")
        fore_raw.append({
            "EpochDateTime": int(parse_utc(row["valid_at"]).timestamp()),
            "Temperature": {"Value": float(cur["temp_f"])},
            "CloudCover": None if cc is None else cc * 100.0,
            "RelativeHumidity": {"Value": None if rh is None else rh * 100.0},
            "Wind": _wind_block(row.get("wind_speed_mph"), row.get("wind_dir_deg"), imperial=False),
        })

    # Today's high: EVERY minute (the 1-minute data's real advantage), resolved against NWS hourly / DSM.
    today_obs = [o for o in observations
                 if parse_utc(o["observed_at"]).astimezone(MIAMI_TZ).date() == now.astimezone(MIAMI_TZ).date()]
    feed_high = (shared.get("today") or {}).get("high_f")
    hf_obs = [(parse_utc(o["observed_at"]), o["temp_f"]) for o in today_obs if o.get("temp_f") is not None]
    if fixes.FIX_F8:
        today_high, today_high_raw = _resolve_known_high(feed_high, hf_obs)
    else:
        today_high, today_high_raw = _resolve_known_high(feed_high, None)

    # Calibrated v2 context: :x0/:x5 minutes only, unless the uncalibrated experiment is switched on.
    all_minutes = (os.environ.get("ONE_MIN_V2_CTX_ALL_MINUTES") or "").strip().lower() in {"1", "true", "yes", "on"}
    ctx_obs = today_obs if all_minutes else [o for o in today_obs if _is_5min(o)]
    try:
        from .v2_live import build_context
        v2_ctx = build_context(ctx_obs, now, today_high)
    except Exception as exc:
        v2_ctx = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "curr_raw": curr_raw,
        "fore_raw": fore_raw,
        "asos_current": {"t0_f": float(cur["temp_f"]),
                         "today_high_f": today_high,
                         "today_high_raw_f": today_high_raw,
                         "observed_at": cur["observed_at"],
                         "pressure_trend_hpa_per_hr": (shared.get("features") or {}).get("pressure_trend_hpa_per_hr"),
                         "source": md["source"],
                         "v2_ctx": v2_ctx},
    }, md


# ── one run ───────────────────────────────────────────────────────────────────

def _run_models(raw):
    from config import fixes

    from .forecast import MODELS, _run_one_model

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, prefix="synoptic1m_shared_")
    json.dump(raw, tmp)
    tmp.close()
    results = {}
    try:
        active = [m for m in MODELS if not (fixes.FIX_F5 and m["name"].endswith("_1h"))]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_run_one_model, m, tmp.name) for m in active]
            for fut in as_completed(futures):
                name, data = fut.result()
                results[name] = data
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    return results


def _run_cycle(raw, md):
    started = time.time()
    asos = raw["asos_current"]
    try:
        results = _run_models(raw)
    except Exception as exc:
        results = {"_runner": {"error": f"{type(exc).__name__}: {exc}"}}
    elapsed = round(time.time() - started, 1)
    today = datetime.now(MIAMI_TZ).date().isoformat()
    with _lock:
        _state["results"] = results
        _state["last_run_at"] = datetime.utcnow().isoformat()
        _state["last_run_seconds"] = elapsed
        _state["last_run_observation"] = asos.get("observed_at")
        _state["asos_current"] = asos
        if _state["runs_date"] != today:
            _state["runs_date"], _state["runs_today"] = today, 0
        _state["runs_today"] += 1
        _state["running"] = False
    print(f"[forecast-1m] models ran on {asos.get('observed_at')} in {elapsed}s")
    _record_snapshot(results, asos, md, elapsed)


def _record_snapshot(results, asos, md, elapsed):
    try:
        from .algorithm_1m import ensemble_forecast
        from .sheets_history_1m import append_forecast

        ens = ensemble_forecast(results)
        if not ens:
            return
        snap = get_temp_snapshot()
        append_forecast(
            observation_time=asos.get("observed_at"),
            data_delay_s=md.get("latest_observation_age_seconds"),
            current_temp_f=snap.get("current_f"),
            known_high_f=snap.get("daily_high_f"),
            forecast_mean_f=ens.get("mean"),
            forecast_mode_f=ens.get("mode"),
            p10=ens.get("p10"), p90=ens.get("p90"),
            n_models=ens.get("n_models"), run_seconds=elapsed,
        )
    except Exception as exc:
        print(f"[forecast-1m] failed to record forecast row ({exc})")


def poll_once():
    """Poll Synoptic; start a model run when a newer observation is available. Returns True if a run started."""
    from weather.asos_parser import parse_utc

    feed = _get_feed()
    now = datetime.now(timezone.utc)
    observations, info = feed.poll(now)
    try:
        raw, md = build_shared(observations, info, now)
    except Exception as exc:
        raw, md = None, {"status": "unavailable", "unavailable_reason": f"{type(exc).__name__}: {exc}"}

    newest = observations[-1]["observed_at"] if observations else None
    with _lock:
        _state["last_poll_at"] = now.isoformat()
        _state["metadata"] = md
        _state["last_error"] = feed.last_error
        _state["newest_observation"] = newest
        _state["newest_latency_seconds"] = feed.receipt_latency_seconds(newest) if newest else None
        if raw is None:
            reason = feed.last_error or md.get("unavailable_reason") or "no 1-minute observation yet"
            _state["waiting"] = {"reason": reason, "since": (_state["waiting"] or {}).get("since") or now.isoformat()}
        else:
            _state["waiting"] = None

    if raw is None:
        return False
    a = raw["asos_current"]
    _update_temp(a.get("t0_f"), a.get("today_high_f"), a.get("today_high_raw_f"), a.get("observed_at"))

    with _lock:
        last = _state["last_run_observation"]
        is_new = last is None or parse_utc(a["observed_at"]) > parse_utc(last)
        if not is_new or _state["running"]:
            return False
        _state["running"] = True
    threading.Thread(target=_run_cycle, args=(raw, md), daemon=True, name="forecast-1m-run").start()
    return True


def _loop():
    time.sleep(STARTUP_DELAY)
    while True:
        started = time.time()
        try:
            poll_once()
        except Exception as exc:
            with _lock:
                _state["last_error"] = f"{type(exc).__name__}: {exc}"
            print(f"[forecast-1m] poll crashed ({exc})")
        time.sleep(max(1.0, POLL_SECONDS - (time.time() - started)))


def start_background():
    """Call once at Django startup. No-op unless SYNOPTIC_TOKEN is set (and ONE_MIN_ENABLED isn't false)."""
    global _started
    if not enabled():
        print("[forecast-1m] disabled (set SYNOPTIC_TOKEN to enable the 1-minute track)")
        return
    with _lock:
        if _started:
            return
        _started = True
        _state["started"] = True
    threading.Thread(target=_loop, daemon=True, name="forecast-1m").start()


def trigger_refresh():
    """Manual: poll now, and run the models even if the newest observation was already used."""
    with _lock:
        _state["last_run_observation"] = None
    threading.Thread(target=poll_once, daemon=True, name="forecast-1m-manual").start()


def get_cache():
    with _lock:
        return {
            "results": dict(_state["results"]),
            "last_run_at": _state["last_run_at"],
            "running": _state["running"],
            "asos_current": _state["asos_current"],
            "loop": {k: _state[k] for k in ("started", "last_poll_at", "last_error", "waiting", "last_run_seconds",
                                            "last_run_observation", "newest_observation",
                                            "newest_latency_seconds", "runs_today")},
            "metadata": _state["metadata"],
            "enabled": enabled(),
            "poll_seconds": POLL_SECONDS,
        }
