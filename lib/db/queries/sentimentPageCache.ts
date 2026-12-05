import { eq } from "drizzle-orm";
import { db } from "../client";
import { sentimentPageCache } from "../schema";

export interface SentimentPageCacheRecord {
  slug: string;
  ticker: string;
  sectionsJson: string;
  priceJson: string | null;
  indexWeeklyJson: string | null;
  expiresAt: string;
  /** Set when re-persisting reused stale content (no genuine regeneration happened) so
   * `dateModified`-facing metadata keeps reflecting the last time content actually changed,
   * rather than advancing on every retry. Defaults to now, as before, when omitted. */
  generatedAt?: string;
}

export function getBySlug(slug: string) {
  return db.query.sentimentPageCache.findFirst({
    where: eq(sentimentPageCache.slug, slug),
  }).sync();
}

/** Slug + last-refresh timestamp for every cached page — used to set sitemap `lastmod`. */
export function listSlugsAndGeneratedAt() {
  return db.query.sentimentPageCache.findMany({
    columns: { slug: true, generatedAt: true },
  }).sync();
}

export function isFresh(row: { expiresAt: string }) {
  return new Date(row.expiresAt).getTime() > Date.now();
}

export function upsert(record: SentimentPageCacheRecord) {
  const now = new Date().toISOString();
  const generatedAt = record.generatedAt ?? now;
  return db
    .insert(sentimentPageCache)
    .values({ ...record, generatedAt, firstGeneratedAt: now })
    .onConflictDoUpdate({
      target: sentimentPageCache.slug,
      set: {
        ticker: record.ticker,
        sectionsJson: record.sectionsJson,
        priceJson: record.priceJson,
        indexWeeklyJson: record.indexWeeklyJson,
        expiresAt: record.expiresAt,
        generatedAt,
        // firstGeneratedAt intentionally omitted — it's set once on insert
        // and must stay stable across every subsequent 24h refresh.
      },
    })
    .returning()
    .get();
}
