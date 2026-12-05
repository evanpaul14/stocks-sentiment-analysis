import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/db/queries/sentimentHistory", () => ({ listSince: vi.fn() }));
vi.mock("@/lib/integrations/yahoo/historical", () => ({ getHistoricalPrices: vi.fn() }));

import { listSince } from "@/lib/db/queries/sentimentHistory";
import { getHistoricalPrices } from "@/lib/integrations/yahoo/historical";
import {
  getSentimentPriceOverlay,
  summarizeOverlay,
  type SentimentPricePoint,
} from "./sentimentPriceOverlay";

const point = (
  date: string,
  price: number | null,
  averageSentiment: number | null = null
): SentimentPricePoint => ({ date, price, averageSentiment, articleCount: 0 });

describe("summarizeOverlay", () => {
  it("says there isn't enough data with fewer than two points of either series", () => {
    expect(summarizeOverlay([point("2026-01-02", 100, 0.5)], "AAPL")).toBe(
      "Not enough sentiment or price history yet to summarize a trend for AAPL."
    );
    expect(summarizeOverlay([], "SPX")).toContain("for SPX");
  });

  it("describes a price rise", () => {
    expect(summarizeOverlay([point("2026-01-02", 100), point("2026-01-05", 110)], "AAPL")).toBe(
      "From Jan 2 to Jan 5, AAPL rose 10.00% (from $100.00 to $110.00)."
    );
  });

  it("describes a price fall, ignoring days with no price", () => {
    const summary = summarizeOverlay(
      [point("2026-01-02", 200), point("2026-01-03", null), point("2026-01-06", 150)],
      "TSLA"
    );
    expect(summary).toBe("From Jan 2 to Jan 6, TSLA fell 25.00% (from $200.00 to $150.00).");
  });

  it("describes the sentiment trend with labels at the ±0.2 thresholds", () => {
    const summary = summarizeOverlay(
      [point("2026-01-02", null, -0.5), point("2026-01-03", null, 0.2), point("2026-01-04", null, 0.21)],
      "NVDA"
    );
    expect(summary).toBe(
      "News sentiment over the same window moved from negative (-0.50) to positive (0.21) on a -1 to +1 scale."
    );
    expect(
      summarizeOverlay([point("2026-01-02", null, 0.2), point("2026-01-03", null, -0.2)], "X")
    ).toContain("from neutral (0.20) to neutral (-0.20)");
  });

  it("combines price and sentiment sentences", () => {
    const summary = summarizeOverlay(
      [point("2026-01-02", 100, 1), point("2026-01-05", 100, -1)],
      "MSFT"
    );
    expect(summary).toBe(
      "From Jan 2 to Jan 5, MSFT rose 0.00% (from $100.00 to $100.00). " +
        "News sentiment over the same window moved from positive (1.00) to negative (-1.00) on a -1 to +1 scale."
    );
  });
});

describe("getSentimentPriceOverlay", () => {
  beforeEach(() => {
    vi.mocked(listSince).mockReturnValue([
      { analyzedAt: "2026-01-02T14:00:00Z", sentiment: "positive" },
      { analyzedAt: "2026-01-02T15:00:00Z", sentiment: "negative" },
      { analyzedAt: "2026-01-02T16:00:00Z", sentiment: "positive" },
      { analyzedAt: "2026-01-04T10:00:00Z", sentiment: "neutral" },
    ] as never);
    vi.mocked(getHistoricalPrices).mockResolvedValue([
      { date: "2026-01-02T00:00:00.000Z", price: 100 },
      { date: "2026-01-05T00:00:00.000Z", price: 105 },
    ] as never);
  });

  it("uppercases the ticker for both lookups", async () => {
    await getSentimentPriceOverlay("aapl");
    expect(listSince).toHaveBeenCalledWith("AAPL", expect.any(String));
    expect(getHistoricalPrices).toHaveBeenCalledWith("AAPL", "3mo");
  });

  it("joins daily average sentiment with price by date, sorted", async () => {
    expect(await getSentimentPriceOverlay("AAPL")).toEqual([
      { date: "2026-01-02", averageSentiment: 0.333, articleCount: 3, price: 100 },
      { date: "2026-01-04", averageSentiment: 0, articleCount: 1, price: null },
      { date: "2026-01-05", averageSentiment: null, articleCount: 0, price: 105 },
    ]);
  });
});
