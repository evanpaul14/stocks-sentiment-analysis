"use client";

import { useEffect, useState, type CSSProperties } from "react";
import Link from "next/link";
import { useWatchlist } from "@/lib/watchlist/useWatchlist";
import type { TrendingItem } from "@/lib/trending/getTrendingSourceData";

type Panel = "watchlist" | "trending";

export function PanelSwitcher() {
  const [panel, setPanel] = useState<Panel>("trending");
  const { entries } = useWatchlist();
  const [trending, setTrending] = useState<TrendingItem[]>([]);

  useEffect(() => {
    if (panel !== "trending") return;
    fetch("/api/trending/stocktwits")
      .then((res) => res.json())
      .then((data) => setTrending(Array.isArray(data) ? data.slice(0, 5) : []))
      .catch(() => setTrending([]));
  }, [panel]);

  return (
    <div className="w-full max-w-md bg-background p-4">
      <div role="group" aria-label="Home panel" className="mb-3 flex gap-1 rounded-none bg-muted p-1 text-sm">
        <button
          type="button"
          onClick={() => setPanel("trending")}
          aria-pressed={panel === "trending"}
          className={`flex-1 rounded-none py-1.5 pointer-coarse:py-3 transition-all duration-200 ${
            panel === "trending" ? "bg-primary font-semibold text-primary-foreground" : "text-muted-foreground hover:text-foreground"
          }`}
        >
          Trending
        </button>
        <button
          type="button"
          onClick={() => setPanel("watchlist")}
          aria-pressed={panel === "watchlist"}
          className={`flex-1 rounded-none py-1.5 pointer-coarse:py-3 transition-all duration-200 ${
            panel === "watchlist" ? "bg-primary font-semibold text-primary-foreground" : "text-muted-foreground hover:text-foreground"
          }`}
        >
          Watchlist
        </button>
      </div>

      {panel === "trending" ? (
        <ul className="space-y-1.5">
          {trending.length === 0 ? (
            <p className="py-4 text-center text-xs text-muted-foreground">Loading…</p>
          ) : (
            trending.map((item, index) => <TeaserRow key={item.symbol} index={index} symbol={item.symbol} label={item.companyName} price={item.price} changePercent={item.changePercent} />)
          )}
        </ul>
      ) : (
        <ul className="space-y-1.5">
          {entries.length === 0 ? (
            <p className="py-4 text-center text-xs text-muted-foreground">
              No stocks in your watchlist yet.
            </p>
          ) : (
            entries
              .slice(0, 5)
              .map((entry, index) => (
                <TeaserRow
                  key={entry.symbol}
                  index={index}
                  symbol={entry.symbol}
                  label={entry.companyName}
                  price={entry.lastPrice}
                  changePercent={entry.lastChangePercent}
                />
              ))
          )}
        </ul>
      )}
    </div>
  );
}

function TeaserRow({
  index,
  symbol,
  label,
  price,
  changePercent,
}: {
  index: number;
  symbol: string;
  label: string;
  price: number | null;
  changePercent: number | null;
}) {
  const isUp = (changePercent ?? 0) >= 0;
  return (
    <li>
      <Link
        href={`/stock/${symbol}`}
        className="flex items-center justify-between gap-3 ticket-row px-3 py-2 text-sm"
        style={{ "--i": index } as CSSProperties}
      >
        <span className="min-w-0 flex-1 truncate text-muted-foreground">
          <span className="ticket-symbol mr-1 text-foreground">{symbol}</span> {label}
        </span>
        <span className="shrink-0 whitespace-nowrap tabular-nums">
          {price != null && (
            <>
              <span>${price.toFixed(2)}</span>{" "}
              {changePercent != null && (
                <span className={isUp ? "text-[var(--color-chart-1)]" : "text-destructive-text"}>
                  {isUp ? "+" : ""}
                  {changePercent.toFixed(2)}%
                </span>
              )}
            </>
          )}
        </span>
      </Link>
    </li>
  );
}
