import { TtlCache } from "@/lib/cache/memory";
import { fetchGoogleMarketNews, fetchGoogleNews } from "./googleNews";
import { fetchYahooMarketNews, fetchYahooNews } from "./yahooNews";
import { fetchAlpacaMarketNews, fetchAlpacaNews } from "./alpacaNews";
import type { NewsArticle } from "./types";

export type { NewsArticle } from "./types";

const ARTICLES_CACHE_TTL_MS =
  Number(process.env.NEWS_ARTICLES_CACHE_TTL_SECONDS ?? 600) * 1000;
const articlesCache = new TtlCache<NewsArticle[]>(ARTICLES_CACHE_TTL_MS);

/** A source returning fewer than this is treated as too thin; keep trying, keep the best. */
const MIN_USEFUL_ARTICLES = 3;

/** Tried in order; the first source with a useful number of articles wins (otherwise the fullest result is used). */
const SOURCES: Array<{
  name: string;
  fetch: (query: string, limit: number) => Promise<NewsArticle[]>;
}> = [
  { name: "google", fetch: fetchGoogleNews },
  { name: "yahoo", fetch: fetchYahooNews },
  { name: "alpaca", fetch: fetchAlpacaNews },
];

/**
 * Per-ticker news, used by /api/search (sentiment excluded, kept fast) and
 * the stock page's sentiment stream. Falls back Google News -> Yahoo -> Alpaca
 * when a source errors (e.g. Google's 429s) or comes back empty. Cached per
 * query+limit so reloading the same stock page doesn't re-fetch the feed (or
 * re-trigger the sentiment stream's per-article classification loop) within
 * the TTL; empty results are not cached so an outage doesn't stick.
 */
export async function getNewsArticles(
  symbol: string,
  limit = 10
): Promise<NewsArticle[]> {
  const key = `${symbol.toUpperCase()}:${limit}`;
  const articles = await articlesCache.getOrCompute(key, async () => {
    let best: NewsArticle[] = [];
    for (const source of SOURCES) {
      try {
        const result = await source.fetch(symbol, limit);
        if (result.length >= Math.min(MIN_USEFUL_ARTICLES, limit)) return result;
        if (result.length > best.length) best = result;
        console.warn(`[news] ${source.name} returned ${result.length} articles for ${symbol}`);
      } catch (error) {
        console.error(`[news] ${source.name} failed for ${symbol}`, error);
      }
    }
    return best;
  });
  if (articles.length === 0) articlesCache.delete(key);
  return articles;
}

/** Tried in order for the market digest; each later source only tops up what's missing. */
const MARKET_SOURCES: Array<{
  name: string;
  fetch: (limit: number) => Promise<NewsArticle[]>;
}> = [
  { name: "google", fetch: fetchGoogleMarketNews },
  { name: "yahoo", fetch: fetchYahooMarketNews },
  { name: "alpaca", fetch: fetchAlpacaMarketNews },
];

/**
 * Market-wide headline digest for the daily market summary. Google News first;
 * if it errors (e.g. 429) or comes back short, Yahoo and then Alpaca fill the
 * remaining slots, de-duplicated by headline.
 */
export async function getMarketNewsDigest(limit = 8): Promise<NewsArticle[]> {
  const seenTitles = new Set<string>();
  const collected: NewsArticle[] = [];

  for (const source of MARKET_SOURCES) {
    const needed = limit - collected.length;
    if (needed <= 0) break;
    try {
      // Over-fetch a little so duplicates of earlier headlines don't leave gaps.
      const articles = await source.fetch(needed + 4);
      let added = 0;
      for (const article of articles) {
        if (collected.length >= limit) break;
        const key = article.title.trim().toLowerCase();
        if (seenTitles.has(key)) continue;
        seenTitles.add(key);
        collected.push(article);
        added++;
      }
      if (added < needed) {
        console.warn(`[news] market digest: ${source.name} added ${added}/${needed} headlines`);
      }
    } catch (error) {
      console.error(`[news] market digest: ${source.name} failed`, error);
    }
  }

  return collected;
}
