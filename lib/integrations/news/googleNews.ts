import Parser from "rss-parser";
import { browserFetchText, HttpStatusError } from "../http/browserFetch";
import { stripHtml, type NewsArticle } from "./types";
import { envNumber } from "@/lib/utils/env";

interface GoogleNewsItem {
  title?: string;
  link?: string;
  pubDate?: string;
  contentSnippet?: string;
  source?: { _?: string; $?: { url?: string } } | string;
}

const parser = new Parser<unknown, GoogleNewsItem>({
  customFields: {
    item: [["source", "source", { keepArray: false }]],
  },
});

function extractSourceName(source: GoogleNewsItem["source"]): string {
  if (!source) return "Unknown";
  if (typeof source === "string") return stripHtml(source) || "Unknown";
  return source._ ?? "Unknown";
}

/**
 * Egress routes to Google News, tried in order. The VPS's own IP goes first;
 * with GOOGLE_NEWS_PROXY_URL set (e.g. Cloudflare WARP's local SOCKS proxy,
 * `socks5://127.0.0.1:40000`) the proxy is only used once direct is
 * rate-limited, and stays the active route until direct's
 * cooldown ends.
 *
 * Each route has its own circuit breaker: after a 429 it's skipped until the
 * cooldown passes. Retrying a rate-limited IP just extends Google's block, and
 * skipping it means callers fall straight through to Yahoo/Alpaca instead of
 * paying for a doomed request first.
 */
interface Route {
  name: string;
  proxyUrl?: string;
  blockedUntil: number;
}

const RATE_LIMIT_COOLDOWN_MS =
  envNumber("GOOGLE_NEWS_COOLDOWN_SECONDS", 1200) * 1000;
/** A dead proxy (WARP daemon down) is retried sooner than a rate-limited IP. */
const PROXY_FAILURE_COOLDOWN_MS = 60_000;

const routes: Route[] = [
  { name: "direct", blockedUntil: 0 },
  ...(process.env.GOOGLE_NEWS_PROXY_URL
    ? [{ name: "proxy", proxyUrl: process.env.GOOGLE_NEWS_PROXY_URL, blockedUntil: 0 }]
    : []),
];

function isRateLimit(error: unknown): error is HttpStatusError {
  // Google serves its "unusual traffic" page as a 503 as well as plain 429s.
  return error instanceof HttpStatusError && (error.status === 429 || error.status === 503);
}

async function fetchGoogleXml(url: string): Promise<string> {
  let lastError: unknown = null;
  for (const route of routes) {
    if (Date.now() < route.blockedUntil) continue;
    try {
      return await browserFetchText(url, { proxyUrl: route.proxyUrl });
    } catch (error) {
      lastError = error;
      if (isRateLimit(error)) {
        const cooldown = Math.max(error.retryAfterMs ?? 0, RATE_LIMIT_COOLDOWN_MS);
        route.blockedUntil = Date.now() + cooldown;
        console.warn(
          `[googleNews] ${route.name} route rate-limited (${error.status}); pausing ${Math.round(cooldown / 60_000)}m`
        );
        continue;
      }
      if (route.proxyUrl && !(error instanceof HttpStatusError)) {
        route.blockedUntil = Date.now() + PROXY_FAILURE_COOLDOWN_MS;
        console.warn(`[googleNews] proxy route failed`, error);
        continue;
      }
      throw error;
    }
  }
  throw lastError ?? new Error("Google News paused after rate limiting (all routes cooling down)");
}

async function fetchGoogleItems(query: string): Promise<GoogleNewsItem[]> {
  const url = `https://news.google.com/rss/search?q=${encodeURIComponent(
    query
  )}&hl=en-US&gl=US&ceid=US:en`;
  const xml = await fetchGoogleXml(url);
  const feed = await parser.parseString(xml);
  return feed.items ?? [];
}

function toArticle(item: GoogleNewsItem): NewsArticle | null {
  if (!item.title || !item.link) return null;
  return {
    title: item.title,
    description: item.contentSnippet ? stripHtml(item.contentSnippet) : "",
    link: item.link,
    publishedAt: item.pubDate ?? null,
    source: extractSourceName(item.source),
  };
}

/** Throws on fetch failure (e.g. 429) so the caller can fall back to another source. */
export async function fetchGoogleNews(query: string, limit: number): Promise<NewsArticle[]> {
  const items = await fetchGoogleItems(`${query} stock`);
  return items
    .slice(0, limit)
    .map(toArticle)
    .filter((a): a is NewsArticle => a !== null);
}

const MARKET_DIGEST_QUERIES = [
  "stock market today",
  "wall street wrap",
  "us stocks closing bell",
];

/**
 * Market-wide headlines from Google News for the daily market summary. Errors
 * per query are logged and skipped; callers top up from other sources.
 */
export async function fetchGoogleMarketNews(
  limit: number
): Promise<NewsArticle[]> {
  const seenTitles = new Set<string>();
  const collected: NewsArticle[] = [];

  for (const query of MARKET_DIGEST_QUERIES) {
    if (collected.length >= limit) break;
    try {
      const items = await fetchGoogleItems(query);
      for (const item of items) {
        if (collected.length >= limit) break;
        const article = toArticle(item);
        if (!article) continue;
        const key = article.title.toLowerCase();
        if (seenTitles.has(key)) continue;
        seenTitles.add(key);
        collected.push(article);
      }
    } catch (error) {
      console.error(`[googleNews] market news query "${query}" failed`, error);
    }
  }

  return collected;
}
