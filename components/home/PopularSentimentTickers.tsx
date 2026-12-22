"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { SEO_SENTIMENT_COMPANIES, companySlug, displayTicker } from "@/lib/utils/tickers";

interface PriceInfo {
  price: number | null;
  changePercent: number | null;
}

/** Time to scroll past one copy of SEO_SENTIMENT_COMPANIES. */
const SECONDS_PER_SET = 28;

export function PopularSentimentTickers() {
  const containerRef = useRef<HTMLDivElement>(null);
  const setRef = useRef<HTMLDivElement>(null);
  // Number of times SEO_SENTIMENT_COMPANIES is repeated to form one "half" of
  // the track. The track renders two of these halves back to back and loops
  // after scrolling by one half, so each half must be at least as wide as the
  // viewport or the loop shows a blank gap before it repeats.
  const [repeat, setRepeat] = useState(1);
  const [prices, setPrices] = useState<Record<string, PriceInfo>>({});

  useEffect(() => {
    let cancelled = false;
    async function loadPrices() {
      try {
        const response = await fetch("/api/trending/prices", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            symbols: SEO_SENTIMENT_COMPANIES.map((c) => c.ticker),
          }),
        });
        if (!response.ok || cancelled) return;
        const snapshots: Array<{
          symbol: string;
          price: number | null;
          changePercent: number | null;
        }> = await response.json();
        if (cancelled) return;
        setPrices(
          Object.fromEntries(
            snapshots.map((s) => [s.symbol, { price: s.price, changePercent: s.changePercent }])
          )
        );
      } catch {
        // silent: fall back to ticker-only display
      }
    }
    loadPrices();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const container = containerRef.current;
    const set = setRef.current;
    if (!container || !set) return;

    const measure = () => {
      const setWidth = set.scrollWidth / repeat;
      const containerWidth = container.clientWidth;
      if (setWidth <= 0) return;
      const needed = Math.ceil(containerWidth / setWidth) + 1;
      setRepeat((current) => (needed > current ? needed : current));
    };

    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    return () => observer.disconnect();
  }, [repeat]);

  // Scrolled from requestAnimationFrame rather than a CSS animation on purpose:
  // a CSS transform animation promotes the whole (many-thousand-px-wide) track
  // to its own compositor layer, and iOS Safari fails to paint that layer's
  // offscreen tiles as they scroll in, leaving the strip mostly blank. A plain
  // 2D transform set per frame only paints the visible part. Don't add
  // will-change/translate3d here, which would bring the giant layer back.
  useEffect(() => {
    const track = setRef.current;
    if (!track) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    // Touch browsers leave :hover stuck on after a tap, so only honor real hover.
    const canHover = window.matchMedia("(hover: hover)");
    let offset = 0;
    let lastTime: number | null = null;
    let frame = 0;

    const tick = (time: number) => {
      // Capped so returning from a background tab doesn't jump the strip.
      const elapsedSeconds = lastTime === null ? 0 : Math.min(time - lastTime, 100) / 1000;
      lastTime = time;

      if (reducedMotion.matches || track.matches(":focus-within")) {
        // Stop outright (not just pause) so a focused link sits still and can
        // be scrolled into view by the overflow container.
        offset = 0;
        track.style.transform = "";
      } else if (!(canHover.matches && track.matches(":hover"))) {
        const halfWidth = track.offsetWidth / 2;
        if (halfWidth > 0) {
          const speed = halfWidth / (SECONDS_PER_SET * repeat);
          offset = (offset + speed * elapsedSeconds) % halfWidth;
          track.style.transform = `translateX(${-offset}px)`;
        }
      }
      frame = requestAnimationFrame(tick);
    };

    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [repeat]);

  const baseSet = Array.from({ length: repeat }, () => SEO_SENTIMENT_COMPANIES).flat();
  const items = [...baseSet, ...baseSet];

  return (
    <div
      ref={containerRef}
      className="relative z-10 w-full overflow-hidden border-y border-border bg-card/60 backdrop-blur motion-reduce:overflow-x-auto"
      onBlur={(e) => {
        // Focusing a link scrolls this overflow container to reveal it; reset
        // once focus leaves so the animated loop starts from a clean offset.
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          e.currentTarget.scrollLeft = 0;
        }
      }}
    >
      {/* pr-8 matches gap-8 so the two halves are exactly equal in width and the
          loop point is seamless. */}
      <div
        ref={setRef}
        className="flex w-max gap-8 py-2 pr-8 whitespace-nowrap"
      >
        {items.map((company, index) => {
          const info = prices[company.ticker];
          const isUp = (info?.changePercent ?? 0) >= 0;
          // Only the first copy of each company is exposed to keyboard and
          // screen-reader users; the rest are visual filler for the loop.
          // (Not `inert`, which would also block mouse clicks on them.)
          const isDuplicate = index >= SEO_SENTIMENT_COMPANIES.length;
          return (
            <Link
              key={`${company.ticker}-${index}`}
              href={`/blog/${companySlug(company.companyName)}`}
              aria-hidden={isDuplicate || undefined}
              tabIndex={isDuplicate ? -1 : undefined}
              className="text-xs text-muted-foreground transition-colors hover:text-foreground"
            >
              <span className="font-medium text-foreground">{displayTicker(company)}</span>{" "}
              {info?.price != null ? (
                <>
                  <span className="tabular-nums">${info.price.toFixed(2)}</span>{" "}
                  {info.changePercent != null && (
                    <span
                      className={`tabular-nums ${isUp ? "text-[var(--color-chart-1)]" : "text-destructive-text"}`}
                    >
                      {isUp ? "+" : ""}
                      {info.changePercent.toFixed(2)}%
                    </span>
                  )}
                </>
              ) : (
                <span>{company.companyName} sentiment</span>
              )}
            </Link>
          );
        })}
      </div>
    </div>
  );
}
