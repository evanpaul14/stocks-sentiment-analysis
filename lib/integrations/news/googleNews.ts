import Parser from "rss-parser";
import { browserFetchText } from "../http/browserFetch";
import { stripHtml, type NewsArticle } from "./types";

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

async function fetchGoogleItems(query: string): Promise<GoogleNewsItem[]> {
  const url = `https://news.google.com/rss/search?q=${encodeURIComponent(
    query
  )}&hl=en-US&gl=US&ceid=US:en`;
  const xml = await browserFetchText(url);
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
