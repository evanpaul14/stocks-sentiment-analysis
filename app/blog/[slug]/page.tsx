import type { Metadata } from "next";
import dynamic from "next/dynamic";
import { notFound } from "next/navigation";
import Link from "next/link";
import Image from "next/image";
import { MDXRemote } from "next-mdx-remote/rsc";
import {
  getAllBlogPosts,
  getAllBlogSlugs,
  getBlogPostBySlug,
  type BlogPost,
} from "@/lib/blog/posts";
import {
  getSeoSentimentPageData,
  type IndexWeeklySnapshot,
  type SeoSentimentPageData,
} from "@/lib/blog/seoSentimentPageData";
import { buildDataPoints, type SeoDataPoints } from "@/lib/integrations/llm7/seoSentimentPage";
import {
  companySlug,
  displayTicker,
  isIndexCompany,
  type SeoSentimentCompany,
} from "@/lib/utils/tickers";
import { formatLongDate, toIsoDateTime } from "@/lib/utils/dates";
import { summarizeOverlay } from "@/lib/sentiment/sentimentPriceOverlay";
import { JsonLd } from "@/lib/seo/JsonLd";
import { articleJsonLd, breadcrumbListJsonLd, faqPageJsonLd } from "@/lib/seo/structuredData";
import { EmailSubscribeForm } from "@/components/marketSummary/EmailSubscribeForm";
import { buttonVariants } from "@/components/ui/button";
import { siteBaseUrl } from "@/lib/seo/siteUrl";

const SentimentPriceOverlayChart = dynamic(() =>
  import("@/components/blog/SentimentPriceOverlayChart").then(
    (m) => m.SentimentPriceOverlayChart
  )
);

interface BlogSlugPageProps {
  params: Promise<{ slug: string }>;
}

// Only pre-render real blog posts; programmatic SEO sentiment pages (whose
// slugs also live at /blog/[slug]) render on-demand and are cached in
// sentiment_page_cache instead — see getSeoSentimentPageData.
export function generateStaticParams() {
  return getAllBlogSlugs().map((slug) => ({ slug }));
}

/** Index pages use the weekly-recap layout only when the weekly snapshot is available. */
function indexWeeklyFor(page: SeoSentimentPageData): IndexWeeklySnapshot | null {
  return isIndexCompany(page.company) ? page.indexWeekly : null;
}

function indexRecapTitle(company: SeoSentimentCompany, indexWeekly: IndexWeeklySnapshot): string {
  return `${company.companyName} Performance This Week — Week of ${indexWeekly.weekOfLabel}`;
}

export async function generateMetadata({ params }: BlogSlugPageProps): Promise<Metadata> {
  const { slug } = await params;

  const post = getBlogPostBySlug(slug);
  if (post) {
    return {
      title: post.frontmatter.title,
      description: post.frontmatter.description,
      alternates: { canonical: `/blog/${slug}` },
      openGraph: {
        title: post.frontmatter.title,
        description: post.frontmatter.description,
        type: "article",
        publishedTime: post.frontmatter.publishedAt,
        url: `/blog/${slug}`,
      },
      twitter: {
        card: "summary_large_image",
        title: post.frontmatter.title,
        description: post.frontmatter.description,
      },
    };
  }

  const seoPage = await getSeoSentimentPageData(slug);
  if (seoPage) {
    const indexWeekly = indexWeeklyFor(seoPage);
    const title = indexWeekly
      ? indexRecapTitle(seoPage.company, indexWeekly)
      : `${seoPage.company.companyName} (${displayTicker(seoPage.company)}) Stock Sentiment Analysis`;
    // The full intro paragraph made a fine H1-adjacent lede but a bad <meta description> — it
    // ran ~600 characters of generic company boilerplate that Google truncated, and didn't
    // contain any of the terms people actually searched (e.g. "aapl stock sentiment
    // analysis"). Build a short, number-driven description instead, same numbers the fallback
    // copy already cites, so it's never inconsistent with the page itself.
    const description = indexWeekly
      ? buildIndexMetaDescription(seoPage.company, indexWeekly)
      : buildStockMetaDescription(seoPage.company, buildDataPoints(seoPage.overlay));
    return {
      title,
      description,
      alternates: { canonical: `/blog/${slug}` },
      openGraph: {
        title,
        description,
        type: "article",
        url: `/blog/${slug}`,
        ...(seoPage.heroImageUrl ? { images: [seoPage.heroImageUrl] } : {}),
      },
      twitter: {
        card: "summary_large_image",
        title,
        description,
      },
    };
  }

  return {};
}

function buildStockMetaDescription(company: SeoSentimentCompany, dp: SeoDataPoints): string {
  const ticker = displayTicker(company);
  const bullishPct =
    dp.daysOfData > 0 ? Math.round((dp.positiveDayCount / dp.daysOfData) * 100) : null;
  const bullishPart = bullishPct != null ? `${bullishPct}% of days net-positive` : "Daily sentiment";
  return `${ticker} stock sentiment: ${bullishPart} across ${dp.totalArticles} news articles over the past ${dp.daysOfData} days. See the daily sentiment vs. price trend for ${company.companyName}.`;
}

/** "The S&P 500 gained 1.23% for the week of …, closing at …." — null without a weekly change. */
function describeIndexWeek(
  company: SeoSentimentCompany,
  indexWeekly: IndexWeeklySnapshot
): string | null {
  if (indexWeekly.weekChangePercent == null) return null;
  const direction = indexWeekly.weekChangePercent >= 0 ? "gained" : "lost";
  const change = Math.abs(indexWeekly.weekChangePercent).toFixed(2);
  const close = indexWeekly.price != null ? `, closing at ${indexWeekly.price.toFixed(2)}` : "";
  return `The ${company.companyName} ${direction} ${change}% for the week of ${indexWeekly.weekOfLabel}${close}.`;
}

function buildIndexMetaDescription(
  company: SeoSentimentCompany,
  indexWeekly: IndexWeeklySnapshot
): string {
  const weekSummary = describeIndexWeek(company, indexWeekly);
  return weekSummary
    ? `${weekSummary} See the full weekly performance and sentiment recap.`
    : `${company.companyName} performance and news sentiment for the week of ${indexWeekly.weekOfLabel}.`;
}

export default async function BlogSlugPage({ params }: BlogSlugPageProps) {
  const { slug } = await params;

  const post = getBlogPostBySlug(slug);
  if (post) return <BlogPostView slug={slug} post={post} />;

  const seoPage = await getSeoSentimentPageData(slug);
  if (seoPage) {
    const indexWeekly = indexWeeklyFor(seoPage);
    return indexWeekly ? (
      <IndexWeeklyRecapView data={seoPage} indexWeekly={indexWeekly} />
    ) : (
      <SeoSentimentPageView data={seoPage} />
    );
  }

  notFound();
}

function SubscribeSection({ className }: { className: string }) {
  return (
    <section className={`${className} rounded-none border border-border bg-card p-4`}>
      <h2 className="mb-2 text-sm font-medium">Get the daily market wrap by email</h2>
      <EmailSubscribeForm />
    </section>
  );
}

function BlogPostView({ slug, post }: { slug: string; post: BlogPost }) {
  const baseUrl = siteBaseUrl();
  const related = getAllBlogPosts()
    .filter((p) => p.slug !== slug)
    .slice(0, 3);

  return (
    <main className="mx-auto max-w-2xl px-4 py-10">
      <JsonLd
        data={articleJsonLd({
          headline: post.frontmatter.title,
          description: post.frontmatter.description,
          datePublished: post.frontmatter.publishedAt,
          url: `${baseUrl}/blog/${slug}`,
          author: post.frontmatter.author,
          image: post.frontmatter.image,
        })}
      />
      <JsonLd
        data={breadcrumbListJsonLd([
          { name: "Home", url: `${baseUrl}/` },
          { name: "Blog", url: `${baseUrl}/blog` },
          { name: post.frontmatter.title, url: `${baseUrl}/blog/${slug}` },
        ])}
      />
      <article>
        <h1 className="text-2xl font-semibold">{post.frontmatter.title}</h1>
        <p className="mt-1 text-xs text-muted-foreground">
          {formatLongDate(post.frontmatter.publishedAt)}
          {" · "}
          {post.frontmatter.author}
        </p>

        <div className="prose prose-invert mt-6 max-w-none text-sm leading-relaxed">
          <MDXRemote source={post.content} />
        </div>
      </article>

      <SubscribeSection className="mt-10" />

      {related.length > 0 && (
        <section className="mt-12 border-t border-border pt-6">
          <h2 className="mb-3 text-sm font-medium text-muted-foreground">More posts</h2>
          <ul className="space-y-1">
            {related.map((p) => (
              <li key={p.slug}>
                <Link href={`/blog/${p.slug}`} className="text-sm hover:underline">
                  {p.frontmatter.title}
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}
    </main>
  );
}

/* ---- Pieces shared by the two programmatic SEO page layouts ---- */

/** Article + breadcrumb JSON-LD for a programmatic SEO page. */
function SeoPageJsonLd({
  data,
  headline,
  breadcrumbName,
}: {
  data: SeoSentimentPageData;
  headline: string;
  breadcrumbName: string;
}) {
  const baseUrl = siteBaseUrl();
  const url = `${baseUrl}/blog/${companySlug(data.company.companyName)}`;
  return (
    <>
      <JsonLd
        data={articleJsonLd({
          headline,
          description: data.sections.intro,
          datePublished: toIsoDateTime(data.firstGeneratedAt),
          dateModified: toIsoDateTime(data.generatedAt),
          url,
          image: data.heroImageUrl ?? undefined,
        })}
      />
      <JsonLd
        data={breadcrumbListJsonLd([
          { name: "Home", url: `${baseUrl}/` },
          { name: "Blog", url: `${baseUrl}/blog` },
          { name: breadcrumbName, url },
        ])}
      />
    </>
  );
}

function SeoHeroAndDate({ data, alt }: { data: SeoSentimentPageData; alt: string }) {
  return (
    <>
      {data.heroImageUrl && (
        <Image
          src={data.heroImageUrl}
          alt={alt}
          width={480}
          height={270}
          className="mt-4 aspect-video w-full max-w-sm rounded-none object-cover"
          priority
        />
      )}

      <p className="mt-3 text-xs text-muted-foreground">
        Last updated {formatLongDate(toIsoDateTime(data.generatedAt))}
      </p>
    </>
  );
}

/** Intro, sentiment summary, overlay chart and outlook — the body both layouts share. */
function SeoPageBody({
  data,
  sentimentHeading,
}: {
  data: SeoSentimentPageData;
  sentimentHeading: string;
}) {
  const { company, sections, overlay } = data;
  return (
    <>
      <div className="prose prose-invert mt-4 max-w-none text-sm leading-relaxed">
        <p>{sections.intro}</p>
        <h2 className="text-lg font-medium">{sentimentHeading}</h2>
        <p>{sections.sentimentSummary}</p>
        <p className="text-xs">
          <Link
            href="/blog/how-we-classify-news-sentiment"
            className="text-muted-foreground underline hover:text-foreground"
          >
            How we classify news sentiment
          </Link>
        </p>
      </div>

      <section className="mt-6 rounded-none border border-border bg-card p-4">
        <h2 className="mb-3 text-sm font-medium text-muted-foreground">
          Sentiment vs. Price (90 days)
        </h2>
        <SentimentPriceOverlayChart data={overlay} />
        <p className="mt-3 text-xs text-muted-foreground">
          {summarizeOverlay(overlay, displayTicker(company))}
        </p>
      </section>

      <div className="prose prose-invert mt-6 max-w-none text-sm leading-relaxed">
        <h2 className="text-lg font-medium">Outlook</h2>
        <p>{sections.prediction}</p>
      </div>
    </>
  );
}

function RelatedCompanies({
  heading,
  companies,
}: {
  heading: string;
  companies: SeoSentimentCompany[];
}) {
  if (companies.length === 0) return null;
  return (
    <section className="mt-10 border-t border-border pt-6">
      <h2 className="mb-3 text-sm font-medium text-muted-foreground">{heading}</h2>
      <ul className="flex flex-wrap gap-2">
        {companies.map((c) => (
          <li key={c.ticker}>
            <Link
              href={`/blog/${companySlug(c.companyName)}`}
              className="rounded-none border border-border px-3 py-1 text-xs hover:bg-muted"
            >
              {c.companyName}
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}

function SeoSentimentPageView({ data }: { data: SeoSentimentPageData }) {
  const { company, sections } = data;
  const ticker = displayTicker(company);

  return (
    <main className="mx-auto max-w-2xl px-4 py-10">
      <SeoPageJsonLd
        data={data}
        headline={`What is the sentiment of ${company.companyName} (${ticker}) Stock?`}
        breadcrumbName={`${company.companyName} Stock Sentiment`}
      />
      <JsonLd
        data={faqPageJsonLd([
          {
            question: `What is the current sentiment for ${company.companyName} (${ticker}) stock?`,
            answer: sections.sentimentSummary,
          },
          {
            question: `What is the outlook for ${company.companyName} (${ticker}) stock?`,
            answer: sections.prediction,
          },
        ])}
      />
      <h1 className="text-2xl font-semibold">
        What is the sentiment of {company.companyName} ({ticker}) Stock?
      </h1>

      <SeoHeroAndDate data={data} alt={`${company.companyName} stock market`} />

      <Link
        href={`/stock/${company.ticker}`}
        className={buttonVariants({ variant: "default", size: "sm", className: "mt-3 w-fit" })}
      >
        View live {ticker} price and news →
      </Link>

      <SeoPageBody data={data} sentimentHeading="Recent Sentiment" />

      <SubscribeSection className="mt-8" />

      <RelatedCompanies heading="Related companies" companies={data.related} />
    </main>
  );
}

/** "+1.23%" / "-0.45%" in the up/down color, or a dash when unknown. */
function SignedPercent({
  value,
  suffix = "",
  className,
}: {
  value: number | null;
  suffix?: string;
  className: string;
}) {
  if (value == null) return <p className={className}>—</p>;
  const isUp = value >= 0;
  return (
    <p
      className={`${className} ${isUp ? "text-[var(--color-chart-1)]" : "text-destructive-text"}`}
    >
      {isUp ? "+" : ""}
      {value.toFixed(2)}%{suffix}
    </p>
  );
}

/**
 * SEO-optimized weekly recap for the three market indices (^DJI, ^IXIC, ^GSPC). Replaces the
 * generic "stock sentiment" framing — which reads oddly for an index and shares almost no
 * keywords with how people actually search for index results — with a title/H1/FAQ built
 * around "<index> performance week of <date>", matching real Search Console queries.
 */
function IndexWeeklyRecapView({
  data,
  indexWeekly,
}: {
  data: SeoSentimentPageData;
  indexWeekly: IndexWeeklySnapshot;
}) {
  const { company, sections } = data;
  const title = indexRecapTitle(company, indexWeekly);

  return (
    <main className="mx-auto max-w-2xl px-4 py-10">
      <SeoPageJsonLd
        data={data}
        headline={title}
        breadcrumbName={`${company.companyName} Weekly Recap`}
      />
      <JsonLd
        data={faqPageJsonLd([
          {
            question: `What was the ${company.companyName}'s performance for the week of ${indexWeekly.weekOfLabel}?`,
            answer: describeIndexWeek(company, indexWeekly) ?? sections.intro,
          },
          {
            question: `What is the current sentiment around the ${company.companyName}?`,
            answer: sections.sentimentSummary,
          },
        ])}
      />
      <h1 className="text-2xl font-semibold">{title}</h1>

      <SeoHeroAndDate data={data} alt={`${company.companyName} performance`} />

      <div className="mt-4 grid grid-cols-2 gap-3">
        <div className="rounded-none border border-border p-3">
          <p className="text-xs text-muted-foreground">Latest close</p>
          <p className="font-medium tabular-nums">
            {indexWeekly.price != null ? indexWeekly.price.toFixed(2) : "—"}
          </p>
          {indexWeekly.dayChangePercent != null && (
            <SignedPercent
              value={indexWeekly.dayChangePercent}
              suffix=" today"
              className="text-xs tabular-nums"
            />
          )}
        </div>
        <div className="rounded-none border border-border p-3">
          <p className="text-xs text-muted-foreground">Week of {indexWeekly.weekOfLabel}</p>
          <SignedPercent
            value={indexWeekly.weekChangePercent}
            className="font-medium tabular-nums"
          />
        </div>
      </div>

      <SeoPageBody data={data} sentimentHeading="This Week's Sentiment" />

      <p className="mt-4">
        <Link href="/market-summary" className="text-sm hover:underline">
          View the latest daily market wrap →
        </Link>
      </p>

      <SubscribeSection className="mt-8" />

      <RelatedCompanies heading="Other indices" companies={data.related} />
    </main>
  );
}
