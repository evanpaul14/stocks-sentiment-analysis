import { getNewsArticles } from "@/lib/integrations/news";
import { classifyAndPersist } from "@/lib/sentiment/classifyAndPersist";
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
      await classifyAndPersist(ticker, companyName, articles);
    } catch (error) {
      console.error(`[mag7-backfill] failed for ${ticker}`, error);
    }
  }
}
