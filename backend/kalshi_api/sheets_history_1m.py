"""
1-MINUTE track: forecast and trade history in the SAME Google Sheet as the 5-minute track, on their own tabs:

  "1min Forecasts"  one row per 1-minute model run
  "1min Trades"     one row per 1-minute paper order (same columns as the "Trades" tab), settled in place

Uses the same credentials / sheet ids as sheets_history.py (GOOGLE_SERVICE_ACCOUNT_JSON or _PATH,
GOOGLE_SHEETS_ID, GOOGLE_TRADES_SHEET_ID). Never raises: when Sheets is not configured everything is a no-op.
"""
import os
import threading
import time
from datetime import datetime, timezone

from .sheets_history import TRADES_HEADER, _COL_PAYOUT, _COL_PL, _COL_STATUS, _open_sheet

FORECASTS_TITLE = "1min Forecasts"
TRADES_TITLE = "1min Trades"
FORECASTS_HEADER = [
    "timestamp", "observation_time", "data_delay_s", "current_temp_f", "known_high_f",
    "forecast_mean_f", "forecast_mode_f", "p10_f", "p90_f", "n_models", "run_seconds",
]
_READ_CACHE_SEC = 10


class _Tab:
    """Lazily opened worksheet (created with its header if missing). Thread-safe, gives up once on failure."""

    def __init__(self, title, header, sheet_env):
        self.title, self.header, self.sheet_env = title, header, sheet_env
        self._ws = None
        self._failed = False
        self._lock = threading.Lock()
        self._rows_cache = None

    def get(self):
        if self._ws is not None or self._failed:
            return self._ws
        with self._lock:
            if self._ws is not None or self._failed:
                return self._ws
            try:
                import gspread
                sheet_id = next((os.environ.get(k) for k in self.sheet_env if os.environ.get(k)), None)
                sheet = _open_sheet(sheet_id)
                try:
                    ws = sheet.worksheet(self.title)
                except gspread.exceptions.WorksheetNotFound:
                    ws = sheet.add_worksheet(title=self.title, rows=2000, cols=len(self.header))
                if not ws.get_all_values():
                    ws.append_row(self.header)
                self._ws = ws
            except Exception as exc:
                self._failed = True
                print(f"[sheets_history_1m] '{self.title}' tab not available, skipping ({exc})")
        return self._ws

    def rows(self):
        cached = self._rows_cache
        if cached is not None and time.monotonic() - cached[0] < _READ_CACHE_SEC:
            return cached[1]
        ws = self.get()
        if ws is None:
            return None
        rows = ws.get_all_values()
        self._rows_cache = (time.monotonic(), rows)
        return rows

    def invalidate(self):
        self._rows_cache = None


_forecasts = _Tab(FORECASTS_TITLE, FORECASTS_HEADER, ("GOOGLE_SHEETS_ID",))
_trades = _Tab(TRADES_TITLE, TRADES_HEADER, ("GOOGLE_TRADES_SHEET_ID", "GOOGLE_SHEETS_ID"))


def _blank(v):
    return "" if v is None else v


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


# ── forecasts ─────────────────────────────────────────────────────────────────

def append_forecast(observation_time, data_delay_s, current_temp_f, known_high_f, forecast_mean_f,
                    forecast_mode_f, p10, p90, n_models, run_seconds):
    ws = _forecasts.get()
    if ws is None:
        return
    try:
        ws.append_row([datetime.now(timezone.utc).isoformat(), _blank(observation_time), _blank(data_delay_s),
                       _blank(current_temp_f), _blank(known_high_f), _blank(forecast_mean_f),
                       _blank(forecast_mode_f), _blank(p10), _blank(p90), _blank(n_models), _blank(run_seconds)])
        _forecasts.invalidate()
    except Exception as exc:
        print(f"[sheets_history_1m] failed to append forecast ({exc})")


def get_recent_forecasts(limit=100):
    try:
        rows = _forecasts.rows()
    except Exception as exc:
        print(f"[sheets_history_1m] failed to read forecasts ({exc})")
        return []
    if not rows or len(rows) <= 1:
        return []
    recent = rows[1:][-limit:]
    recent.reverse()

    def cell(r, i):
        return r[i] if len(r) > i and r[i] != "" else None

    return [{
        "timestamp": cell(r, 0), "observation_time": cell(r, 1), "data_delay_s": _to_float(cell(r, 2)),
        "current_temp_f": _to_float(cell(r, 3)), "known_high_f": _to_float(cell(r, 4)),
        "model_forecast_f": _to_float(cell(r, 5)), "forecast_mode_f": _to_float(cell(r, 6)),
        "p10_f": _to_float(cell(r, 7)), "p90_f": _to_float(cell(r, 8)), "n_models": _to_int(cell(r, 9)),
        "run_seconds": _to_float(cell(r, 10)),
    } for r in recent]


# ── trades (same columns and settlement rule as the "Trades" tab) ─────────────

def append_trade(market_ticker, market_label, action, side, price_cents, contracts, cash_delta_cents,
                 realized_pl_cents, status="open", payout_cents=None, model_prob=None, kalshi_prob=None,
                 balance_after_cents=None):
    ws = _trades.get()
    if ws is None:
        return
    try:
        ws.append_row([
            datetime.now(timezone.utc).isoformat(), market_ticker, market_label, action, side,
            price_cents, contracts, cash_delta_cents, _blank(realized_pl_cents),
            status, _blank(payout_cents), _blank(model_prob), _blank(kalshi_prob), _blank(balance_after_cents),
        ])
        _trades.invalidate()
    except Exception as exc:
        print(f"[sheets_history_1m] failed to append trade ({exc})")


def settle_trades(market_ticker, side, won):
    ws = _trades.get()
    if ws is None:
        return 0
    try:
        rows = ws.get_all_values()
        updates = []
        for index, row in enumerate(rows[1:], start=2):
            if len(row) < 7 or row[1] != market_ticker or row[4] != side or row[3] != "buy":
                continue
            if len(row) > _COL_STATUS - 1 and row[_COL_STATUS - 1] not in ("", "open"):
                continue
            contracts = float(row[6])
            cost_cents = -int(float(row[7]))
            payout = int(round(contracts * 100)) if won else 0
            updates.append({"range": f"I{index}:K{index}",
                            "values": [[payout - cost_cents, "won" if won else "lost", payout]]})
        if updates:
            ws.batch_update(updates)
            _trades.invalidate()
        return len(updates)
    except Exception as exc:
        print(f"[sheets_history_1m] failed to settle {market_ticker} {side} ({exc})")
        return 0


def get_recent_trades(limit=100):
    try:
        rows = _trades.rows()
    except Exception as exc:
        print(f"[sheets_history_1m] failed to read trades ({exc})")
        return []
    if not rows or len(rows) <= 1:
        return []
    recent = rows[1:][-limit:]
    recent.reverse()

    def cell(r, i):
        return r[i] if len(r) > i and r[i] != "" else None

    return [{
        "timestamp": cell(r, 0), "market_ticker": cell(r, 1), "market_label": cell(r, 2),
        "action": cell(r, 3), "side": cell(r, 4), "price_cents": _to_int(cell(r, 5)),
        "contracts": _to_float(cell(r, 6)), "cash_delta_cents": _to_int(cell(r, 7)),
        "realized_pl_cents": _to_int(cell(r, _COL_PL - 1)),
        "status": cell(r, _COL_STATUS - 1) or ("open" if cell(r, 3) == "buy" and cell(r, 8) is None else "closed"),
        "payout_cents": _to_int(cell(r, _COL_PAYOUT - 1)), "model_prob": _to_float(cell(r, 11)),
        "kalshi_prob": _to_float(cell(r, 12)), "balance_after_cents": _to_int(cell(r, 13)),
    } for r in recent]
