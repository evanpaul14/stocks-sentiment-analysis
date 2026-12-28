import type { CSSProperties } from "react";

// Uneven on purpose, so the leading edge reads as a price chart, not a curtain.
const DELAYS_MS = [90, 30, 120, 0, 70, 150, 40, 110, 20, 80];

/** Full-bleed candlesticks. The parent's `data-motion` picks the animation (see globals.css). */
export function CandleColumns() {
  return (
    <div aria-hidden="true" className="candles">
      {DELAYS_MS.map((delay, index) => (
        <span key={index} style={{ "--delay": `${delay}ms` } as CSSProperties} />
      ))}
    </div>
  );
}
