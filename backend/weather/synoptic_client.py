"""
Synoptic Data client for the 1-MINUTE KMIA ASOS feed (station KMIA1M, network 258 "HF-ASOS").

Used ONLY by the 1-minute track (kalshi_api/forecast_1m.py). The 5-minute track (asos_client.py / LDM) never
imports this module, and this module never touches the 5-minute feed's cache or state files.

What the feed is (measured 2026-11-30, see the experiments notes in the 1-minute track docs):
  * one record per minute, typically available ~2-3.5 minutes after its observation time;
  * temperature / dew point in WHOLE degrees C (the same rounding as the 5-minute HFMETAR feed), agreeing with the
    5-minute value on every shared minute;
  * altimeter (Pa), wind speed/gust (m/s), wind direction (deg), visibility (statute miles even with units=metric),
    low cloud coverage (oktas), precip.

Records are mapped onto the SAME normalized observation schema as asos_parser (validate_and_complete), so the
nowcast, the shared model input and the model scripts work unchanged.

Environment:
    SYNOPTIC_TOKEN             required (never logged, never sent anywhere but api.synopticdata.com)
    SYNOPTIC_1MIN_STATION      default KMIA1M
    SYNOPTIC_TIMEOUT_SECONDS   default 20
"""
import os
import re
import threading
from datetime import datetime, timedelta, timezone

import requests

from . import asos_parser, config as cfg, meteo
from .asos_client import hours_needed

API_URL = "https://api.synopticdata.com/v2/stations/timeseries"
REPORT_SOURCE = "SYNOPTIC_1MIN"
SOURCE_ID = "SYNOPTIC_HFASOS_1MIN"
SOURCE_LABEL = "Synoptic HF-ASOS 1-minute (KMIA1M)"
INCREMENTAL_MINUTES = 20          # each regular poll re-reads this many minutes (catches late rows)
FULL_REFRESH_SECONDS = 30 * 60    # and the whole window is re-read this often (repairs any gap)
CACHE_KEEP_HOURS = 30


class SynopticError(Exception):
    """A failed request. The message never contains the token."""


def token():
    return (os.environ.get("SYNOPTIC_TOKEN") or "").strip()


def configured():
    return bool(token())


def station():
    return (os.environ.get("SYNOPTIC_1MIN_STATION") or "KMIA1M").strip().upper()


def _timeout():
    try:
        return float(os.environ.get("SYNOPTIC_TIMEOUT_SECONDS") or 20)
    except ValueError:
        return 20.0


def _redact(text, tok):
    text = str(text)
    return text.replace(tok, "***") if tok else text


def fetch_raw(minutes, session=None):
    """GET the last `minutes` of the 1-minute station. Returns the parsed JSON. Raises SynopticError."""
    tok = token()
    if not tok:
        raise SynopticError("SYNOPTIC_TOKEN is not set on the backend")
    params = {"stid": station(), "recent": int(minutes), "units": "metric", "obtimezone": "utc", "token": tok}
    http = session or requests
    try:
        resp = http.get(API_URL, params=params, timeout=_timeout(),
                        headers={"User-Agent": cfg.HTTP_USER_AGENT})
    except requests.RequestException as exc:
        raise SynopticError(f"connection problem: {type(exc).__name__}") from None   # never echo the URL
    if resp.status_code != 200:
        raise SynopticError(f"HTTP {resp.status_code}: {_redact(resp.text[:200], tok)}")
    try:
        data = resp.json()
    except ValueError:
        raise SynopticError("response is not JSON") from None
    summary = data.get("SUMMARY") or {}
    if str(summary.get("RESPONSE_CODE")) != "1":
        raise SynopticError(f"Synoptic error: {_redact(summary.get('RESPONSE_MESSAGE'), tok)}")
    return data


def _col(obs, name):
    """First `<name>_set_N` column (the measured one; *_set_1d are derived)."""
    keys = sorted(k for k in obs if re.fullmatch(rf"{name}_set_\d+", k))
    return obs.get(keys[0]) if keys else None


def parse_records(data, rejected=None):
    """Synoptic timeseries JSON -> normalized observations (asos_parser schema), ascending, one per minute."""
    stations = data.get("STATION") or []
    if not stations:
        return []
    obs = stations[0].get("OBSERVATIONS") or {}
    times = obs.get("date_time") or []
    cols = {k: _col(obs, k) for k in ("air_temp", "dew_point_temperature", "wind_speed", "wind_gust",
                                       "wind_direction", "altimeter", "visibility", "low_cloud_coverage")}

    def at(name, i):
        col = cols.get(name)
        if not col or i >= len(col):
            return None
        return asos_parser._num(col[i])

    out = []
    for i, t in enumerate(times):
        when = asos_parser.parse_utc(t)
        if when is None:
            continue
        oktas = at("low_cloud_coverage", i)
        raw = dict(
            station=cfg.ASOS_STATION,            # same station, different instrument stream
            observed_at_dt=when,
            temp_c=at("air_temp", i),
            dewpoint_c=at("dew_point_temperature", i),
            relative_humidity=None,
            wind_speed_mph=meteo.ms_to_mph(at("wind_speed", i)),
            wind_gust_mph=meteo.ms_to_mph(at("wind_gust", i)),
            wind_dir_deg=at("wind_direction", i),
            pressure_hpa=meteo.pa_to_hpa(at("altimeter", i)),
            station_pressure_hpa=None,
            cloud_fraction=None if oktas is None else max(0.0, min(1.0, oktas / 8.0)),
            visibility_miles=at("visibility", i),
            weather=None,
            report_source=REPORT_SOURCE,
        )
        lo, hi = cfg.QC_TEMP_C
        if raw["temp_c"] is not None and not (lo <= raw["temp_c"] <= hi):
            raw["temp_c"] = None
        o = asos_parser.validate_and_complete(raw, rejected)
        if o is not None:
            o["source"] = SOURCE_ID
            out.append(o)
    return asos_parser.deduplicate(out)


class SynopticFeed:
    """In-memory 1-minute observation cache. One incremental request per poll; a full re-read every 30 min."""

    def __init__(self):
        self._lock = threading.Lock()
        self._by_minute = {}          # minute (aware UTC) -> observation
        self._last_full = None        # monotonic-ish wall time of the last full-window read
        self._first_seen = {}         # minute -> when this process first received it (latency)
        self.last_error = None
        self.last_success_at = None
        self.requests = 0
        self._session = requests.Session()

    def poll(self, now=None):
        """Fetch new rows. Returns (observations ascending, info). Never raises."""
        now = now or datetime.now(timezone.utc)
        full = self._last_full is None or (now - self._last_full).total_seconds() >= FULL_REFRESH_SECONDS
        minutes = int(hours_needed(now) * 60) + 5 if full else INCREMENTAL_MINUTES
        info = {"sources": [], "errors": [], "rejected": [], "full_refresh": full, "requested_minutes": minutes}
        try:
            data = fetch_raw(minutes, session=self._session)
            self.requests += 1
            rows = parse_records(data, info["rejected"])
            with self._lock:
                for o in rows:
                    key = asos_parser.parse_utc(o["observed_at"]).replace(second=0, microsecond=0)
                    if key not in self._first_seen:
                        self._first_seen[key] = now
                    self._by_minute[key] = o
                cutoff = now - timedelta(hours=CACHE_KEEP_HOURS)
                for k in [k for k in self._by_minute if k < cutoff]:
                    self._by_minute.pop(k, None)
                    self._first_seen.pop(k, None)
            if full:
                self._last_full = now
            self.last_error = None
            self.last_success_at = now.isoformat()
            info["sources"].append(REPORT_SOURCE)
            info["rows_received"] = len(rows)
        except SynopticError as exc:
            self.last_error = str(exc)
            info["errors"].append(str(exc))
            self.requests += 1
        info["last_poll_success"] = not info["errors"]
        info["source_status"] = "ok" if not info["errors"] else "fetch_error"
        return self.observations(), info

    def observations(self):
        with self._lock:
            return [self._by_minute[k] for k in sorted(self._by_minute)]

    def receipt_latency_seconds(self, observed_at):
        """Seconds between an observation's time and when this process first received it (None if unknown)."""
        when = asos_parser.parse_utc(observed_at)
        if when is None:
            return None
        key = when.replace(second=0, microsecond=0)
        with self._lock:
            seen = self._first_seen.get(key)
        return None if seen is None else round((seen - when).total_seconds(), 1)
