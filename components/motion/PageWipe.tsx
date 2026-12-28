"use client";

import { useState } from "react";
import { usePathname } from "next/navigation";
import { CandleColumns } from "@/components/motion/CandleColumns";

/**
 * Candlesticks cover the screen and clear upward when moving between sections.
 * Skipped on first load (it would delay the first paint for search visitors)
 * and within a section, e.g. switching Trending tabs.
 */
export function PageWipe() {
  const section = usePathname().split("/")[1];
  const [state, setState] = useState({ section, count: 0 });
  if (section !== state.section) {
    setState({ section, count: state.count + 1 });
  }
  if (state.count === 0) return null;

  return (
    <div
      key={state.count}
      data-motion="clear"
      className="pointer-events-none fixed inset-0 z-50 overflow-hidden motion-reduce:hidden"
    >
      <CandleColumns />
    </div>
  );
}
