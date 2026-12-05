import type { Metadata } from "next";
import dynamic from "next/dynamic";
import { headers } from "next/headers";
import Link from "next/link";
import { notFound, permanentRedirect, redirect } from "next/navigation";
import { getStockPageData } from "@/lib/stock/getStockPageData";
import { computeSentimentVerdict, getArticleSentiments } from "@/lib/stock/getArticleSentiments";
import { SentimentVerdictBadge } from "@/components/stock/SentimentVerdictBadge";
import { peekMovementInsight } from "@/lib/integrations/llm7/movementInsight";
import { SymbolNotFoundError } from "@/lib/integrations/yahoo/search";
import { CompanyLogo } from "@/components/stock/CompanyLogo";
import { LivePrice } from "@/components/stock/LivePrice";
import { SentimentStream } from "@/components/stock/SentimentStream";
import { WatchlistToggleButton } from "@/components/watchlist/WatchlistToggleButton";
import { MovementInsight } from "@/components/stock/MovementInsight";
import { StockTwitsCard } from "@/components/stock/StockTwitsCard";
import { SentimentPriceOverlaySection } from "@/components/stock/SentimentPriceOverlaySection";
import { SearchLimitPrompt } from "@/components/stock/SearchLimitPrompt";
import { getCurrentUser } from "@/lib/auth/currentUser";
import { recordAnonSearch, type AnonSearchStatus } from "@/lib/ratelimit/anonSearchLimit";
import { isVerifiedCrawler } from "@/lib/ratelimit/verifiedCrawler";
import { getClientIp } from "@/lib/ratelimit/withRateLimit";
import { JsonLd } from "@/lib/seo/JsonLd";
import { breadcrumbListJsonLd } from "@/lib/seo/structuredData";
import { companySlug, findSeoCompanyByTicker } from "@/lib/utils/tickers";
import { siteBaseUrl } from "@/lib/seo/siteUrl";

const PriceChart = dynamic(
  () => import("@/components/stock/PriceChart").then((m) => m.PriceChart),
  { loading: () => <div className="h-64 w-full animate-pulse rounded-none bg-muted" /> }
);

interface StockPageProps {
  params: Promise<{ symbol: string }>;
}

export async function generateMetadata({ params }: StockPageProps): Promise<Metadata> {
  const { symbol } = await params;
  const canonical = `/stock/${symbol.toUpperCase()}`;
  try {
    const { stockInfo } = await getStockPageData(symbol);
    // Ticker + "stock price" queries (e.g. "tsla stock price") are dominated by Yahoo/Google
    // Finance and aren't winnable here — but ticker + "sentiment" queries are this app's
    // niche, so lead the <title>/description with sentiment. This only affects search-result
    // metadata; the on-page heading below is unchanged.
    const title = `${stockInfo.companyName} (${stockInfo.symbol}) Stock Sentiment & Price`;
    const description = `AI-powered news sentiment analysis for ${stockInfo.companyName} (${stockInfo.symbol}), plus live price and historical chart.`;
    return {
      title,
      description,
      alternates: { canonical },
      openGraph: { title, description, url: canonical, type: "website" },
      twitter: { card: "summary_large_image", title, description },
    };
  } catch {
    return { title: `${symbol.toUpperCase()} — Stock Sentiment`, alternates: { canonical } };
  }
}

function decodeURIComponentSafe(value: string): string {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

export default async function StockPage({ params }: StockPageProps) {
  const { symbol } = await params;

  let data;
  try {
    data = await getStockPageData(symbol);
  } catch (error) {
    if (error instanceof SymbolNotFoundError) notFound();
    throw error;
  }

  // Canonicalize the URL: /stock/microsoft, /stock/msft, /stock/Msft -> /stock/MSFT.
  // Case-only differences are deterministic, so they get a cacheable 308. Name -> ticker
  // depends on Yahoo's search results (which can change), so it gets a 307 that browsers
  // and crawlers won't pin.
  const requested = decodeURIComponentSafe(symbol);
  if (requested !== data.symbol) {
    const target = `/stock/${encodeURIComponent(data.symbol)}`;
    if (requested.toUpperCase() === data.symbol) permanentRedirect(target);
    redirect(target);
  }

  const { stockInfo, historicalData, articles } = data;

  const searchStatus = await getAnonSearchStatus(stockInfo.symbol);
  if (searchStatus?.limited) {
    return (
      <main className="mx-auto max-w-3xl px-4 py-10">
        <SearchLimitPrompt symbol={stockInfo.symbol} {...searchStatus}>
          <header className="mb-6 flex items-center gap-3">
            <CompanyLogo symbol={stockInfo.symbol} companyName={stockInfo.companyName} />
            <div>
              <p className="text-sm text-muted-foreground">{stockInfo.symbol}</p>
              <h1 className="text-2xl font-semibold">{stockInfo.companyName}</h1>
            </div>
          </header>
        </SearchLimitPrompt>
      </main>
    );
  }

  const articleSentiments = await getArticleSentiments(
    stockInfo.symbol,
    stockInfo.companyName,
    articles
  );
  // Don't block the page on the LLM: use the insight only if it's already cached
  // (so SSR/crawlers still see it); otherwise the client component lazy-loads it.
  const movementInsight = peekMovementInsight(stockInfo.symbol) ?? null;

  const verdict = computeSentimentVerdict(articleSentiments);
  const seoCompany = findSeoCompanyByTicker(stockInfo.symbol);

  const baseUrl = siteBaseUrl();

  return (
    <main className="mx-auto max-w-3xl px-4 py-10">
      <JsonLd
        data={breadcrumbListJsonLd([
          { name: "Home", url: `${baseUrl}/` },
          { name: stockInfo.symbol, url: `${baseUrl}/stock/${stockInfo.symbol}` },
        ])}
      />
      <header className="mb-6">
        {verdict && (
          <div className="mb-3">
            <SentimentVerdictBadge verdict={verdict} />
          </div>
        )}
        <div className="flex items-center gap-3">
          <CompanyLogo symbol={stockInfo.symbol} companyName={stockInfo.companyName} />
          <div>
            <p className="text-sm text-muted-foreground">{stockInfo.symbol}</p>
            <h1 className="text-2xl font-semibold">{stockInfo.companyName}</h1>
          </div>
        </div>
        <div className="mt-2 flex items-center justify-between gap-3">
          <LivePrice
            symbol={stockInfo.symbol}
            initialPrice={stockInfo.currentPrice}
            initialChangePercent={stockInfo.regularMarketChangePercent}
            postMarketChange={stockInfo.postMarketChange}
            postMarketChangePercent={stockInfo.postMarketChangePercent}
          />
          <WatchlistToggleButton
            symbol={stockInfo.symbol}
            companyName={stockInfo.companyName}
            price={stockInfo.currentPrice}
            changePercent={stockInfo.regularMarketChangePercent}
          />
        </div>
      </header>

      <section className="mb-8 rounded-none border border-border bg-card p-4">
        <PriceChart
          symbol={stockInfo.symbol}
          data={historicalData}
        />
      </section>

      <MovementInsight
        symbol={stockInfo.symbol}
        changePercent={stockInfo.regularMarketChangePercent}
        initialInsight={movementInsight}
      />

      <section className="mb-8 grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
        <StatTile label="Market Cap" value={formatLargeNumber(stockInfo.marketCap)} />
        <StatTile label="P/E Ratio" value={stockInfo.peRatio?.toFixed(2) ?? "—"} />
        <StatTile label="Day Range" value={formatRange(stockInfo.dayLow, stockInfo.dayHigh)} />
        <StatTile
          label="52wk Range"
          value={formatRange(stockInfo.fiftyTwoWeekLow, stockInfo.fiftyTwoWeekHigh)}
        />
        <StatTile label="Volume" value={formatLargeNumber(stockInfo.volume)} />
        <StatTile label="Sector" value={stockInfo.sector ?? "—"} />
      </section>

      <section className="mb-8">
        <div className="mb-3 flex items-center justify-between gap-3">
          <h2 className="text-lg font-medium">News Sentiment</h2>
          <Link
            href="/blog/how-we-classify-news-sentiment"
            className="shrink-0 text-xs text-muted-foreground underline hover:text-foreground"
          >
            How we classify sentiment
          </Link>
        </div>
        <SentimentStream
          ticker={stockInfo.symbol}
          articles={articles}
          initialResults={articleSentiments}
        />
      </section>

      <StockTwitsCard symbol={stockInfo.symbol} />
      <SentimentPriceOverlaySection symbol={stockInfo.symbol} />

      {seoCompany && (
        <p className="mt-6 text-sm">
          <Link
            href={`/blog/${companySlug(seoCompany.companyName)}`}
            className="text-primary underline hover:no-underline"
          >
            Read the full {stockInfo.symbol} sentiment analysis →
          </Link>
        </p>
      )}
      {searchStatus && <SearchLimitPrompt symbol={stockInfo.symbol} {...searchStatus} />}
    </main>
  );
}

/** Counts this lookup against the visitor's IP; null for signed-in users and verified crawlers (unmetered). */
async function getAnonSearchStatus(symbol: string): Promise<AnonSearchStatus | null> {
  const requestHeaders = await headers();
  const ip = getClientIp({ headers: requestHeaders });
  // No trustworthy IP (e.g. local dev without the proxy) — don't lump everyone into one bucket.
  if (ip === "unknown") return null;
  if (await isVerifiedCrawler(ip, requestHeaders.get("user-agent"))) return null;
  if (await getCurrentUser({ headers: requestHeaders })) return null;
  return recordAnonSearch(ip, symbol);
}

function StatTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-none border border-border p-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="font-medium">{value}</p>
    </div>
  );
}

function formatRange(low: number | null, high: number | null): string {
  if (low == null || high == null) return "—";
  return `$${low.toFixed(2)} – $${high.toFixed(2)}`;
}

function formatLargeNumber(value: number | null): string {
  if (value == null) return "—";
  if (value >= 1e12) return `$${(value / 1e12).toFixed(2)}T`;
  if (value >= 1e9) return `$${(value / 1e9).toFixed(2)}B`;
  if (value >= 1e6) return `$${(value / 1e6).toFixed(2)}M`;
  return value.toLocaleString();
}
