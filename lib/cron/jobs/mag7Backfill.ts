import { getNewsArticles } from "@/lib/integrations/news";
import { classifySentimentBatch } from "@/lib/integrations/sentiment/classify";
import * as sentimentHistory from "@/lib/db/queries/sentimentHistory";
import { SEO_SENTIMENT_COMPANIES } from "@/lib/utils/tickers";

/**
 * Weekly backfill: classify+persist fresh sentiment for every SEO sentiment company/index,
 * so pages get sentiment data even without organic /stock/<ticker> traffic (the mechanism
 * individual stock pages otherwise rely on). Originally MAG7-only, hence the file/job name.
 */
/**
 * Pause between companies so the job doesn't fire a burst of back-to-back
 * Google News requests (bursts are what trip its 429s from the VPS IP).
 */
const DELAY_BETWEEN_COMPANIES_MS = 8_000;

export async function runMag7SentimentJob() {
  for (const [index, { ticker, companyName }] of SEO_SENTIMENT_COMPANIES.entries()) {
    if (index > 0) await new Promise((resolve) => setTimeout(resolve, DELAY_BETWEEN_COMPANIES_MS));
    try {
      // Search by company name, not raw ticker — index tickers like "^GSPC" make a poor
      // Google News query, while "S&P 500" reliably surfaces relevant coverage.
      const articles = await getNewsArticles(companyName, 10);
      const pending = [];
      for (const article of articles) {
        const existing = await sentimentHistory.findExisting(ticker, article.link);
        if (!existing) pending.push(article);
      }
      if (pending.length === 0) continue;

      const results = await classifySentimentBatch(
        companyName,
        pending.map((article) => ({ title: article.title, description: article.description }))
      );
      for (const [i, article] of pending.entries()) {
        const result = results[i];
        if (result.status === "rejected") {
          console.error(`[mag7-backfill] classification failed for ${ticker}`, result.reason);
          continue;
        }
        await sentimentHistory.insert({
          ticker,
          articleTitle: article.title,
          articleLink: article.link,
          articleSource: article.source,
          articlePublishedAt: article.publishedAt,
          sentiment: result.value,
        });
      }
    } catch (error) {
      console.error(`[mag7-backfill] failed for ${ticker}`, error);
    }
  }
}
