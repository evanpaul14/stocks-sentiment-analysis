"use client";

import { useEffect, useState } from "react";

interface MovementInsightProps {
  symbol: string;
  changePercent: number | null;
  /**
   * Insight already generated server-side, so the initial SSR HTML —
   * what crawlers and AI bots see — already contains the explanation
   * sentence instead of a "loading" placeholder.
   */
  initialInsight?: InsightResult | null;
}

interface InsightResult {
  summary: string;
  source: string;
}

const THRESHOLD_PERCENT = 3;

type FetchState =
  | { status: "loading" }
  | { status: "success"; insight: InsightResult }
  | { status: "error" };

export function MovementInsight({
  symbol,
  changePercent,
  initialInsight,
}: MovementInsightProps) {
  // A single discriminated status keeps loading/success/error mutually
  // exclusive, so a success can never leave a stale error flag set.
  const [state, setState] = useState<FetchState>(
    initialInsight ? { status: "success", insight: initialInsight } : { status: "loading" }
  );
  const [retryCount, setRetryCount] = useState(0);

  const qualifies = changePercent != null && Math.abs(changePercent) >= THRESHOLD_PERCENT;

  useEffect(() => {
    if (!qualifies) return;
    if (initialInsight && retryCount === 0) return;

    // "loading" is set by the initial state and the retry handler, not here —
    // setting state synchronously in an effect triggers cascading renders.
    let cancelled = false;

    fetch("/api/movement-insight", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol }),
    })
      .then((res) => res.json())
      .then((data) => {
        if (cancelled) return;
        const result = data.movement_insight ?? null;
        setState(result ? { status: "success", insight: result } : { status: "error" });
      })
      .catch(() => {
        if (!cancelled) setState({ status: "error" });
      });

    return () => {
      cancelled = true;
    };
  }, [symbol, changePercent, retryCount, qualifies, initialInsight]);

  if (!qualifies) return null;

  return (
    <section className="mb-8 slip p-5 pb-8">
      <h2 className="section-title mb-2">Why is it moving?</h2>
      {/* Polite live region so the loading -> result/error swap is announced. */}
      <div aria-live="polite">
        {state.status === "loading" ? (
          <p className="text-sm">Analyzing recent headlines…</p>
        ) : state.status === "error" ? (
          <div className="flex items-center justify-between gap-3">
            <p className="text-sm">
              We couldn&apos;t generate an explanation for this move right now.
            </p>
            <button
              type="button"
              onClick={() => {
                setState({ status: "loading" });
                setRetryCount((n) => n + 1);
              }}
              className="shrink-0 bg-background px-3 py-1.5 text-sm font-semibold text-foreground hover:bg-[var(--cobalt)]"
            >
              Retry
            </button>
          </div>
        ) : (
          <p className="text-base leading-relaxed font-medium">{state.insight.summary}</p>
        )}
      </div>
    </section>
  );
}
