"use client";

// Side-by-side summary of the 5-minute track (LDM / NOAA feed) and the 1-minute track (Synoptic).
// Read-only: it only displays what the two tracks already compute.

import { useCallback, useEffect, useState, type ReactNode } from "react";
import type { OneMinuteState } from "./OneMinuteTrack";

type Bracket = { label: string; ticker: string; is_dead: boolean; model_prob: number | null };

export type FiveMinuteSummary = {
  temp?: { current_f: number | null; daily_high_f: number | null; daily_high_display_f?: number | null };
  forecast?: { ensemble?: { mean?: number }; last_run_at: string | null };
  analysis?: Bracket[];
} | null;

type PaperSummary = {
  account: { cash_cents: number; starting_cash_cents: number; realized_pl_cents: number; wins: number; losses: number;
             invested_cents: number; auto_enabled: boolean };
};

type SourceHealth = {
  latest_observation?: { observed_at: string | null; age_seconds: number | null };
  latency?: { observation_age_at_receipt_seconds?: number } | null;
};

function usd(cents: number | null | undefined) {
  if (cents == null) return "—";
  return (cents / 100).toLocaleString("en-US", { style: "currency", currency: "USD" });
}

function signed(cents: number | null | undefined) {
  if (cents == null) return "—";
  return `${cents > 0 ? "+" : cents < 0 ? "−" : ""}${usd(Math.abs(cents))}`;
}

function hhmm(iso: string | null | undefined) {
  return iso ? new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "—";
}

function secs(s: number | null | undefined) {
  if (s == null) return "—";
  return s < 120 ? `${Math.round(s)}s` : `${(s / 60).toFixed(1)} min`;
}

function top(analysis?: Bracket[]) {
  const live = (analysis ?? []).filter((b) => !b.is_dead && b.model_prob != null);
  if (!live.length) return null;
  return live.reduce((a, b) => ((b.model_prob ?? 0) > (a.model_prob ?? 0) ? b : a));
}

async function getJson<T>(url: string): Promise<T | null> {
  try {
    const res = await fetch(url, { cache: "no-store" });
    return res.ok ? ((await res.json()) as T) : null;
  } catch {
    return null;
  }
}

export default function TrackCompare({ five, one }: { five: FiveMinuteSummary; one: OneMinuteState | null }) {
  const [src5, setSrc5] = useState<SourceHealth | null>(null);
  const [paper5, setPaper5] = useState<PaperSummary | null>(null);
  const [paper1, setPaper1] = useState<PaperSummary | null>(null);

  const load = useCallback(async () => {
    const [s, p5, p1] = await Promise.all([
      getJson<SourceHealth>("/api/kalshi/weather/source"),
      getJson<PaperSummary>("/api/kalshi/autotrader/state"),
      getJson<PaperSummary>("/api/kalshi/1m/autotrader/state"),
    ]);
    setSrc5(s);
    setPaper5(p5);
    setPaper1(p1);
  }, []);

  useEffect(() => {
    load();
    const t = window.setInterval(load, 15_000);
    return () => window.clearInterval(t);
  }, [load]);

  const top5 = top(five?.analysis);
  const top1 = top(one?.analysis);
  const pl = (p: PaperSummary | null) => p?.account.realized_pl_cents;

  const rows: Array<{ label: string; a: ReactNode; b: ReactNode; hint?: string }> = [
    { label: "Newest reading", a: hhmm(src5?.latest_observation?.observed_at), b: hhmm(one?.feed?.newest_observation) },
    {
      label: "Arrived after", hint: "seconds between the observation time and when the backend first had it",
      a: secs(src5?.latency?.observation_age_at_receipt_seconds), b: secs(one?.feed?.receipt_latency_seconds),
    },
    { label: "Current temp", a: five?.temp?.current_f != null ? `${five.temp.current_f.toFixed(1)}°F` : "—",
      b: one?.temp?.current_f != null ? `${one.temp.current_f.toFixed(1)}°F` : "—" },
    { label: "Recorded high", a: (five?.temp?.daily_high_display_f ?? five?.temp?.daily_high_f) != null ? `${five?.temp?.daily_high_display_f ?? five?.temp?.daily_high_f}°F` : "—",
      b: (one?.temp?.daily_high_display_f ?? one?.temp?.daily_high_f) != null ? `${one?.temp?.daily_high_display_f ?? one?.temp?.daily_high_f}°F` : "—" },
    { label: "Forecast high", a: five?.forecast?.ensemble?.mean != null ? `${five.forecast.ensemble.mean.toFixed(1)}°F` : "—",
      b: one?.forecast?.ensemble?.mean != null ? `${one.forecast.ensemble.mean.toFixed(1)}°F` : "—" },
    { label: "Top bracket", a: top5 ? `${top5.label} · ${((top5.model_prob ?? 0) * 100).toFixed(0)}%` : "—",
      b: top1 ? `${top1.label} · ${((top1.model_prob ?? 0) * 100).toFixed(0)}%` : "—" },
    { label: "Last model run", a: five?.forecast?.last_run_at ? hhmm(five.forecast.last_run_at + "Z") : "—",
      b: one?.forecast?.last_run_at ? hhmm(one.forecast.last_run_at + "Z") : "—" },
    { label: "Paper cash", a: usd(paper5?.account.cash_cents), b: usd(paper1?.account.cash_cents) },
    {
      label: "Realized P/L",
      a: <span className={(pl(paper5) ?? 0) > 0 ? "pt-pos" : (pl(paper5) ?? 0) < 0 ? "pt-neg" : ""}>{signed(pl(paper5))}</span>,
      b: <span className={(pl(paper1) ?? 0) > 0 ? "pt-pos" : (pl(paper1) ?? 0) < 0 ? "pt-neg" : ""}>{signed(pl(paper1))}</span>,
    },
    { label: "Win / loss", a: paper5 ? `${paper5.account.wins}W · ${paper5.account.losses}L` : "—",
      b: paper1 ? `${paper1.account.wins}W · ${paper1.account.losses}L` : "—" },
  ];

  return (
    <section className="tc-strip">
      <table className="tc-table">
        <thead>
          <tr>
            <th></th>
            <th>5-minute track <span className="tc-sub">LDM / NOAA HFMETAR</span></th>
            <th>1-minute track <span className="tc-sub">Synoptic KMIA1M</span></th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label}>
              <th title={r.hint}>{r.label}</th>
              <td>{r.a}</td>
              <td>{r.b}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
