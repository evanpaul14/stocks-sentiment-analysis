import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("./googleNews", () => ({ fetchGoogleNews: vi.fn(), fetchGoogleMarketNews: vi.fn() }));
vi.mock("./yahooNews", () => ({ fetchYahooNews: vi.fn(), fetchYahooMarketNews: vi.fn() }));
vi.mock("./alpacaNews", () => ({ fetchAlpacaNews: vi.fn(), fetchAlpacaMarketNews: vi.fn() }));

import { fetchGoogleMarketNews, fetchGoogleNews } from "./googleNews";
import { fetchYahooMarketNews, fetchYahooNews } from "./yahooNews";
import { fetchAlpacaMarketNews, fetchAlpacaNews } from "./alpacaNews";
import { getMarketNewsDigest, getNewsArticles } from "./index";
import type { NewsArticle } from "./types";

const articles = (source: string, n: number, prefix = source): NewsArticle[] =>
  Array.from({ length: n }, (_, i) => ({
    title: `${prefix} headline ${i}`,
    description: "",
    link: `https://example.com/${prefix}/${i}`,
    publishedAt: null,
    source,
  }));

beforeEach(() => {
  vi.spyOn(console, "warn").mockImplementation(() => {});
  vi.spyOn(console, "error").mockImplementation(() => {});
  for (const fn of [fetchGoogleNews, fetchYahooNews, fetchAlpacaNews]) {
    vi.mocked(fn).mockReset().mockResolvedValue([]);
  }
  for (const fn of [fetchGoogleMarketNews, fetchYahooMarketNews, fetchAlpacaMarketNews]) {
    vi.mocked(fn).mockReset().mockResolvedValue([]);
  }
});

// The article caches are module-level, so each test uses its own symbol.
describe("getNewsArticles", () => {
  it("uses Google when it returns enough articles, without trying the others", async () => {
    vi.mocked(fetchGoogleNews).mockResolvedValue(articles("google", 5));
    const result = await getNewsArticles("AAA");
    expect(result.map((a) => a.source)).toEqual(Array(5).fill("google"));
    expect(fetchYahooNews).not.toHaveBeenCalled();
  });

  it("falls through to Yahoo when Google throws", async () => {
    vi.mocked(fetchGoogleNews).mockRejectedValue(new Error("429"));
    vi.mocked(fetchYahooNews).mockResolvedValue(articles("yahoo", 4));
    const result = await getNewsArticles("BBB");
    expect(result[0].source).toBe("yahoo");
    expect(fetchAlpacaNews).not.toHaveBeenCalled();
  });

  it("keeps the fullest result when every source is thin", async () => {
    vi.mocked(fetchGoogleNews).mockResolvedValue(articles("google", 1));
    vi.mocked(fetchYahooNews).mockResolvedValue(articles("yahoo", 2));
    vi.mocked(fetchAlpacaNews).mockResolvedValue(articles("alpaca", 1));
    const result = await getNewsArticles("CCC");
    expect(result.map((a) => a.source)).toEqual(["yahoo", "yahoo"]);
  });

  it("caches by uppercased symbol and slices per caller", async () => {
    vi.mocked(fetchGoogleNews).mockResolvedValue(articles("google", 10));
    expect(await getNewsArticles("ddd", 3)).toHaveLength(3);
    expect(await getNewsArticles("DDD", 6)).toHaveLength(6);
    expect(fetchGoogleNews).toHaveBeenCalledTimes(1);
    expect(fetchGoogleNews).toHaveBeenCalledWith("ddd", 10);
  });

  it("doesn't cache an empty result, so the next call retries", async () => {
    expect(await getNewsArticles("EEE")).toEqual([]);
    vi.mocked(fetchGoogleNews).mockResolvedValue(articles("google", 3));
    expect(await getNewsArticles("EEE")).toHaveLength(3);
    expect(fetchGoogleNews).toHaveBeenCalledTimes(2);
  });

  it("serves the last good result when every source later comes back thin", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    try {
      vi.mocked(fetchGoogleNews).mockResolvedValue(articles("google", 4, "old"));
      await getNewsArticles("FFF");

      // Past the 30-minute main cache TTL, within the 24h stale window.
      vi.advanceTimersByTime(31 * 60 * 1000);
      vi.mocked(fetchGoogleNews).mockRejectedValue(new Error("429"));
      vi.mocked(fetchYahooNews).mockResolvedValue(articles("yahoo", 1));

      const result = await getNewsArticles("FFF");
      expect(result.map((a) => a.title)).toEqual(articles("google", 4, "old").map((a) => a.title));
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("getMarketNewsDigest", () => {
  it("tops up from later sources, de-duplicating headlines case-insensitively", async () => {
    vi.mocked(fetchGoogleMarketNews).mockResolvedValue(articles("google", 3));
    vi.mocked(fetchYahooMarketNews).mockResolvedValue([
      { ...articles("yahoo", 1)[0], title: "  GOOGLE HEADLINE 0 " },
      ...articles("yahoo", 3),
    ]);
    const digest = await getMarketNewsDigest(5);
    expect(digest.map((a) => a.title)).toEqual([
      "google headline 0",
      "google headline 1",
      "google headline 2",
      "yahoo headline 0",
      "yahoo headline 1",
    ]);
    expect(fetchYahooMarketNews).toHaveBeenCalledWith(2 + 4);
    expect(fetchAlpacaMarketNews).not.toHaveBeenCalled();
  });

  it("keeps going when a source fails", async () => {
    vi.mocked(fetchGoogleMarketNews).mockRejectedValue(new Error("429"));
    vi.mocked(fetchYahooMarketNews).mockResolvedValue(articles("yahoo", 1));
    vi.mocked(fetchAlpacaMarketNews).mockResolvedValue(articles("alpaca", 5));
    const digest = await getMarketNewsDigest(3);
    expect(digest.map((a) => a.source)).toEqual(["yahoo", "alpaca", "alpaca"]);
  });

  it("returns what it has when every source is short", async () => {
    vi.mocked(fetchGoogleMarketNews).mockResolvedValue(articles("google", 1));
    expect(await getMarketNewsDigest(8)).toHaveLength(1);
  });
});
