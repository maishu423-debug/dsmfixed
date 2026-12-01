"use client";

// Collapsible wrapper for one track (5-minute or 1-minute). Collapsing only HIDES the content: it stays mounted,
// so its polling keeps running and the comparison strip at the top stays up to date.
// The open/closed choice is remembered per browser (localStorage).

import { useEffect, useState, type ReactNode } from "react";

export default function TrackSection({
  title,
  badge,
  storageKey,
  defaultOpen,
  children,
}: {
  title: string;
  badge?: string;
  storageKey: string;
  defaultOpen: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);

  useEffect(() => {
    const saved = window.localStorage.getItem(storageKey);
    if (saved === "open" || saved === "closed") setOpen(saved === "open");
  }, [storageKey]);

  function toggle() {
    setOpen((cur) => {
      window.localStorage.setItem(storageKey, cur ? "closed" : "open");
      return !cur;
    });
  }

  return (
    <section className={`track-section ${open ? "track-section--open" : ""}`}>
      <button className="track-section-head" onClick={toggle} aria-expanded={open}>
        <span className="track-section-chevron" aria-hidden>{open ? "▾" : "▸"}</span>
        <span className="track-section-title">{title}</span>
        {badge && <span className="om-badge">{badge}</span>}
        <span className="track-section-hint">{open ? "Collapse" : "Expand"}</span>
      </button>
      <div className="track-section-body" hidden={!open}>
        {children}
      </div>
    </section>
  );
}
