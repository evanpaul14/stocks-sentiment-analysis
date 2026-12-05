import type { NewsArticle } from "@/lib/integrations/news";
import { classifySentimentBatch, type SentimentLabel } from "@/lib/integrations/sentiment/classify";
import * as sentimentHistory from "@/lib/db/queries/sentimentHistory";

export interface ClassifiedArticle {
  article: NewsArticle;
  /** Null when classification (or saving it) failed; see `error`. */
  sentiment: SentimentLabel | null;
  /** True when the label came from sentiment_history rather than a new classification. */
  cached: boolean;
  error?: unknown;
}

/**
 * The one path from "articles about a ticker" to stored sentiment labels, shared by the stock
 * page, /api/sentiment and the weekly backfill job: reuse any label already in
 * sentiment_history for (ticker, link), classify the rest in one batch, and persist the new
 * labels. Results come back in input order; failures are logged and reported per article so
 * one bad article doesn't lose the others.
 */
export async function classifyAndPersist(
  ticker: string,
  companyName: string,
  articles: NewsArticle[]
): Promise<ClassifiedArticle[]> {
  // Empty links are stored as NULL, which the (ticker, link) unique index never dedupes.
  const linkOf = (article: NewsArticle) => article.link || null;

  const existing = await Promise.all(
    articles.map((article) => sentimentHistory.findExisting(ticker, linkOf(article)))
  );

  const pending = articles.filter((_, i) => !existing[i]);
  const classified =
    pending.length > 0
      ? await classifySentimentBatch(
          companyName,
          pending.map((article) => ({ title: article.title, description: article.description }))
        )
      : [];

  let nextPending = 0;
  return Promise.all(
    articles.map(async (article, i): Promise<ClassifiedArticle> => {
      const row = existing[i];
      if (row) return { article, sentiment: row.sentiment, cached: true };

      const result = classified[nextPending++];
      if (result.status === "rejected") {
        console.error(`[sentiment] classification failed for ${ticker}`, result.reason);
        return { article, sentiment: null, cached: false, error: result.reason };
      }

      try {
        const inserted = await sentimentHistory.insert({
          ticker,
          articleTitle: article.title,
          articleLink: linkOf(article),
          articleSource: article.source ?? null,
          articlePublishedAt: article.publishedAt ?? null,
          sentiment: result.value,
        });
        // A concurrent request may have stored this (ticker, link) first; prefer its label.
        return { article, sentiment: inserted?.sentiment ?? result.value, cached: false };
      } catch (error) {
        console.error(`[sentiment] saving sentiment failed for ${ticker}`, error);
        return { article, sentiment: null, cached: false, error };
      }
    })
  );
}
