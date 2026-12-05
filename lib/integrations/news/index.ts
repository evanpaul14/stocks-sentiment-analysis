import { TtlCache } from "@/lib/cache/memory";
import { fetchGoogleMarketNews, fetchGoogleNews } from "./googleNews";
import { fetchYahooMarketNews, fetchYahooNews } from "./yahooNews";
import { fetchAlpacaMarketNews, fetchAlpacaNews } from "./alpacaNews";
import type { NewsArticle } from "./types";
import { envNumber } from "@/lib/utils/env";

export type { NewsArticle } from "./types";

const ARTICLES_CACHE_TTL_MS =
  envNumber("NEWS_ARTICLES_CACHE_TTL_SECONDS", 1800) * 1000;
const articlesCache = new TtlCache<NewsArticle[]>(ARTICLES_CACHE_TTL_MS);

/**
 * Last good result per symbol, kept much longer than the main cache. Served
 * when every source errors or comes back thin (e.g. Google is rate-limiting
 * and Yahoo/Alpaca have nothing for a small ticker): day-old headlines beat
 * an empty page.
 */
const STALE_ARTICLES_TTL_MS = 24 * 60 * 60 * 1000;
const staleArticlesCache = new TtlCache<NewsArticle[]>(STALE_ARTICLES_TTL_MS, 1000);

/** Fetched once per symbol and sliced per caller; `limit` above this is capped. */
const MAX_ARTICLES = 10;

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
 * symbol so reloading the same stock page doesn't re-fetch the feed (or
 * re-trigger the sentiment stream's per-article classification loop) within
 * the TTL; empty results are not cached so an outage doesn't stick. If every
 * source comes back thin, the last good result (up to a day old) is served.
 */
export async function getNewsArticles(
  symbol: string,
  limit = 10
): Promise<NewsArticle[]> {
  // Keyed by symbol alone (not limit) so a 6-article and a 10-article caller
  // share one upstream fetch.
  const key = symbol.toUpperCase();
  const articles = await articlesCache.getOrCompute(key, async () => {
    let best: NewsArticle[] = [];
    for (const source of SOURCES) {
      try {
        const result = await source.fetch(symbol, MAX_ARTICLES);
        if (result.length >= MIN_USEFUL_ARTICLES) {
          staleArticlesCache.set(key, result);
          return result;
        }
        if (result.length > best.length) best = result;
        console.warn(`[news] ${source.name} returned ${result.length} articles for ${symbol}`);
      } catch (error) {
        console.error(`[news] ${source.name} failed for ${symbol}`, error);
      }
    }
    const stale = staleArticlesCache.get(key);
    if (stale && stale.length > best.length) {
      console.warn(`[news] serving last good result (${stale.length} articles) for ${symbol}`);
      return stale;
    }
    return best;
  });
  if (articles.length === 0) articlesCache.delete(key);
  return articles.slice(0, limit);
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
