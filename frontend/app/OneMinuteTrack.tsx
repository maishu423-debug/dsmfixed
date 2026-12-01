"use client";

// 1-minute track: forecast + paper trading fed by Synoptic's 1-minute KMIA data (backend /api/kalshi/1m/...).
// Self-contained: the 5-minute panels above are untouched and keep their own data.

import { useCallback, useEffect, useRef, useState } from "react";
import PaperTrading, { type BookPrices, type Recommendation } from "./PaperTrading";

const API = "/api/kalshi/1m";
const MODEL_KEYS = ["accuweather_2h", "accuweather_3h", "var_2h", "var_3h"] as const;
const MODEL_LABEL: Record<string, string> = {
  accuweather_2h: "AccuWeather +2h", accuweather_3h: "AccuWeather +3h", var_2h: "VAR(1) +2h", var_3h: "VAR(1) +3h",
};

type ModelResult = {
  error?: string; T0?: number; mean?: number; mode?: number; mode_prob?: number; p10?: number; p90?: number;
};

type Bracket = {
  ticker: string; label: string; yes_ask_cents: number | null; yes_bid_cents: number | null;
  no_ask_cents: number | null; is_dead: boolean; model_prob: number | null; rank: number;
};

export type OneMinuteState = {
  track: "1m";
  forecast: {
    models: Record<string, ModelResult>;
    ensemble: { mean?: number; mode?: number; mode_prob?: number; p10?: number; p90?: number; n_models?: number };
    last_run_at: string | null;
    running: boolean;
  };
  temp: { current_f: number | null; daily_high_f: number | null; daily_high_display_f?: number | null;
          daily_high_raw_f?: number | null; observed_at?: string | null };
  feed: {
    enabled: boolean; poll_seconds: number; source: string | null; status: string | null;
    newest_observation: string | null; observation_age_seconds: number | null;
    receipt_latency_seconds: number | null; last_poll_at: string | null; last_error: string | null;
    waiting: { reason: string; since: string } | null; last_run_seconds: number | null;
    last_run_observation: string | null; runs_today: number | null;
  };
  analysis: Bracket[];
  recommendation: Recommendation;
  models_ready: boolean;
};

type HistoryRow = {
  timestamp: string; observation_time: string | null; data_delay_s: number | null;
  current_temp_f: number | null; known_high_f: number | null; model_forecast_f: number | null;
};

function hhmm(iso: string | null | undefined) {
  if (!iso) return "—";
  return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function secs(s: number | null | undefined) {
  if (s == null) return "—";
  return s < 120 ? `${Math.round(s)}s` : `${(s / 60).toFixed(1)} min`;
}

export default function OneMinuteTrack({
  books,
  onState,
}: {
  books: BookPrices[];
  onState?: (s: OneMinuteState | null) => void;
}) {
  const [state, setState] = useState<OneMinuteState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>([]);
  const [refreshing, setRefreshing] = useState(false);
  const lastRunRef = useRef<string | null>(null);
  const onStateRef = useRef(onState);
  onStateRef.current = onState;

  const load = useCallback(async () => {
    try {
      const res = await fetch(`${API}/algorithm/state`, { cache: "no-store" });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(`1-minute API ${res.status}${typeof data.error === "string" ? `: ${data.error}` : ""}`);
      }
      const s = (await res.json()) as OneMinuteState;
      setState(s);
      setError(null);
      onStateRef.current?.(s);
    } catch (err) {
      setError(err instanceof Error ? err.message : "1-minute track unavailable.");
    }
  }, []);

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch(`${API}/algorithm/forecast-history?limit=150`, { cache: "no-store" });
      if (res.ok) setHistory(((await res.json()).history ?? []) as HistoryRow[]);
    } catch {
      // keep the last rows
    }
  }, []);

  useEffect(() => {
    load();
    loadHistory();
    const t = window.setInterval(load, 5_000);
    return () => window.clearInterval(t);
  }, [load, loadHistory]);

  // New forecast row lands in the sheet after every run: reload the history then.
  useEffect(() => {
    const run = state?.forecast?.last_run_at ?? null;
    if (run && run !== lastRunRef.current) {
      lastRunRef.current = run;
      loadHistory();
    }
  }, [state?.forecast?.last_run_at, loadHistory]);

  async function refresh() {
    setRefreshing(true);
    try {
      await fetch(`${API}/algorithm/refresh`, { method: "POST" });
      window.setTimeout(load, 8_000);
    } finally {
      setRefreshing(false);
    }
  }

  const feed = state?.feed;
  const ens = state?.forecast?.ensemble;
  const high = state?.temp?.daily_high_display_f ?? state?.temp?.daily_high_f;
  const live = (state?.analysis ?? []).filter((b) => !b.is_dead);

  return (
    <section className="om-track">
      <div className="om-track-head">
        <h2 className="algo-title">1-Minute Track</h2>
        <span className="om-badge">Synoptic KMIA1M · 1-minute data</span>
      </div>

      <div className="algo-layout">
        <section className="algo-panel">
          <div className="algo-header">
            <div className="algo-title-row">
              {state?.temp?.current_f != null && (
                <span className="algo-temp">Current Temp: {state.temp.current_f.toFixed(1)}°F</span>
              )}
              {high != null && (
                <span className="algo-temp algo-temp--high">
                  Recorded High: {high}°F
                  {state?.temp?.daily_high_raw_f != null && Math.abs(state.temp.daily_high_raw_f - high) >= 0.05 && (
                    <span className="algo-temp-raw"> (feed {state.temp.daily_high_raw_f.toFixed(1)}°F)</span>
                  )}
                </span>
              )}
              {state?.models_ready && ens?.mean != null && (
                <span className="algo-direction algo-dir--flat">Model Forecast: ~{ens.mean.toFixed(1)}°F</span>
              )}
            </div>
            <div className="algo-controls">
              <button
                className="algo-btn algo-btn--refresh"
                onClick={refresh}
                disabled={refreshing || !feed?.enabled || (state?.forecast?.running ?? false)}
              >
                {state?.forecast?.running ? "Running models…" : "Refresh Forecast"}
              </button>
            </div>
          </div>

          {error && <p className="algo-error">{error}</p>}
          {feed && !feed.enabled && (
            <p className="algo-error">1-minute track is off: set SYNOPTIC_TOKEN on the backend service and redeploy.</p>
          )}
          {feed?.waiting && (
            <p className="algo-running">
              ⏳ Waiting for Synoptic 1-minute data since {hhmm(feed.waiting.since)} — {feed.waiting.reason}. Polling every {feed.poll_seconds}s.
            </p>
          )}

          <div className="om-feed">
            <span>Newest reading <strong>{hhmm(feed?.newest_observation)}</strong></span>
            <span>arrived after <strong>{secs(feed?.receipt_latency_seconds)}</strong></span>
            <span>age now <strong>{secs(feed?.observation_age_seconds)}</strong></span>
            <span>last run on <strong>{hhmm(feed?.last_run_observation)}</strong> in <strong>{secs(feed?.last_run_seconds)}</strong></span>
            <span>runs today <strong>{feed?.runs_today ?? 0}</strong></span>
            <span>poll every <strong>{feed?.poll_seconds ?? 60}s</strong></span>
          </div>

          <h3 className="algo-section-title">Forecast Models</h3>
          <div className="model-grid">
            {MODEL_KEYS.map((key) => {
              const m = state?.forecast?.models?.[key];
              return (
                <div key={key} className={`model-card ${m?.error ? "model-card--error" : ""}`}>
                  <div className="model-name">{MODEL_LABEL[key]}</div>
                  {!m ? (
                    <div className="model-error">No data yet</div>
                  ) : m.error ? (
                    <div className="model-error">{m.error.slice(0, 400)}</div>
                  ) : (
                    <>
                      <div className="model-main">{m.mode != null ? `${m.mode}°F` : "—"}<span className="model-sub"> mode</span></div>
                      <div className="model-meta">
                        <span>peak {m.mode_prob != null ? `${(m.mode_prob * 100).toFixed(1)}%` : "—"}</span>
                        <span>mean {m.mean?.toFixed(1)}°F</span>
                      </div>
                      <div className="model-ci">
                        <span className="ci-low">{m.p10?.toFixed(1)}</span><span className="ci-bar">──────</span>
                        <span className="ci-high">{m.p90?.toFixed(1)}</span><span className="ci-label">10–90th</span>
                      </div>
                    </>
                  )}
                </div>
              );
            })}
            {ens && (ens.n_models ?? 0) > 0 && (
              <div className="model-card model-card--ensemble">
                <div className="model-name">Daily High Forecast ({ens.n_models} models)</div>
                <div className="model-main">{ens.mode != null ? `${ens.mode}°F` : "—"}<span className="model-sub"> mode</span></div>
                <div className="model-meta">
                  <span>peak {ens.mode_prob != null ? `${(ens.mode_prob * 100).toFixed(1)}%` : "—"}</span>
                  <span>mean {ens.mean?.toFixed(1)}°F</span>
                </div>
                <div className="model-ci">
                  <span className="ci-low">{ens.p10}</span><span className="ci-bar">──────</span>
                  <span className="ci-high">{ens.p90}</span><span className="ci-label">10–90th</span>
                </div>
              </div>
            )}
          </div>
          {state?.forecast?.last_run_at && (
            <p className="algo-hint">Last run: {new Date(state.forecast.last_run_at + "Z").toLocaleTimeString()}</p>
          )}

          {live.length > 0 && (
            <div className="ev-table-wrap">
              <h3 className="algo-section-title">
                Bracket Analysis<span className="algo-hint-inline"> — 1-minute model probability per bracket</span>
              </h3>
              <table className="ev-table">
                <thead>
                  <tr><th>#</th><th>Bracket</th><th>YES ask</th><th>YES bid</th><th>NO ask</th><th>Model Prob</th></tr>
                </thead>
                <tbody>
                  {(state?.analysis ?? []).map((b) => (
                    <tr key={b.ticker} className={`ev-row ${b.is_dead ? "ev-row--dead" : ""}`}>
                      <td>{b.is_dead ? "✕" : b.rank}</td>
                      <td>{b.label || b.ticker.split("-").pop()}</td>
                      <td>{b.yes_ask_cents != null ? `${b.yes_ask_cents}¢` : "-"}</td>
                      <td>{b.yes_bid_cents != null ? `${b.yes_bid_cents}¢` : "-"}</td>
                      <td>{b.no_ask_cents != null ? `${b.no_ask_cents}¢` : "-"}</td>
                      <td className={!b.is_dead && b.model_prob != null && b.model_prob >= 0.15 ? "dir-ok" : ""}>
                        {b.is_dead ? "dead" : b.model_prob != null ? `${(b.model_prob * 100).toFixed(1)}%` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <aside className="forecast-history-panel">
          <h3 className="algo-section-title">
            Forecast History<span className="algo-hint-inline"> — “1min Forecasts” tab, a row per run</span>
          </h3>
          {history.length === 0 ? (
            <p className="algo-hint">No history yet — the first row lands after the first 1-minute model run.</p>
          ) : (
            <div className="forecast-history-scroll">
              <table className="forecast-history-table">
                <thead><tr><th>Obs</th><th>Delay</th><th>Current</th><th>Forecast</th></tr></thead>
                <tbody>
                  {history.map((r) => (
                    <tr key={r.timestamp}>
                      <td>{hhmm(r.observation_time ?? r.timestamp)}</td>
                      <td>{secs(r.data_delay_s)}</td>
                      <td>{r.current_temp_f != null ? `${r.current_temp_f.toFixed(1)}°F` : "—"}</td>
                      <td>{r.model_forecast_f != null ? `${r.model_forecast_f.toFixed(1)}°F` : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </aside>
      </div>

      <PaperTrading
        books={books}
        recommendation={state?.recommendation}
        apiBase={API}
        title="Paper Trading — 1-minute"
        sheetTab="1min Trades"
      />
    </section>
  );
}
