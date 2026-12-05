import Image from "next/image";
import { JsonLd } from "@/lib/seo/JsonLd";
import { articleJsonLd, breadcrumbListJsonLd, faqPageJsonLd } from "@/lib/seo/structuredData";
import { siteBaseUrl } from "@/lib/seo/siteUrl";

interface IndexSnapshot {
  symbol: string;
  name: string;
  price: number | null;
  changePercent: number | null;
}

interface MarketSummaryArticleProps {
  title: string;
  body: string;
  indexSnapshotJson: string;
  createdAt: string;
  slug: string;
  imageUrl?: string | null;
  imagePhotographerName?: string | null;
  imagePhotographerProfileUrl?: string | null;
}

export function MarketSummaryArticle({
  title,
  body,
  indexSnapshotJson,
  createdAt,
  slug,
  imageUrl,
  imagePhotographerName,
  imagePhotographerProfileUrl,
}: MarketSummaryArticleProps) {
  let indexes: IndexSnapshot[] = [];
  try {
    indexes = JSON.parse(indexSnapshotJson);
  } catch {
    indexes = [];
  }

  const dateLabel = new Date(createdAt).toLocaleDateString("en-US", {
    year: "numeric",
    month: "long",
    day: "numeric",
  });

  const faqItems = indexes
    .filter((index): index is IndexSnapshot & { changePercent: number } => index.changePercent != null)
    .map((index) => ({
      question: `What was the ${index.name}'s percent change on ${dateLabel}?`,
      answer: `The ${index.name} closed at ${
        index.price != null ? index.price.toFixed(2) : "an unavailable price"
      }, a change of ${index.changePercent >= 0 ? "+" : ""}${index.changePercent.toFixed(2)}% for the day.`,
    }));

  const baseUrl = siteBaseUrl();

  return (
    <article>
      <JsonLd
        data={articleJsonLd({
          headline: title,
          description: body.slice(0, 200),
          datePublished: createdAt,
          url: `${baseUrl}/market-summary/${slug}`,
          image: imageUrl ?? undefined,
        })}
      />
      <JsonLd
        data={breadcrumbListJsonLd([
          { name: "Home", url: `${baseUrl}/` },
          { name: "Market Summary", url: `${baseUrl}/market-summary` },
          { name: title, url: `${baseUrl}/market-summary/${slug}` },
        ])}
      />
      {faqItems.length > 0 && <JsonLd data={faqPageJsonLd(faqItems)} />}
      <h1 className="text-2xl font-semibold">{title}</h1>
      <p className="mt-1 text-xs text-muted-foreground">{dateLabel}</p>

      {imageUrl && (
        <figure className="mt-4 w-full">
          <Image
            src={imageUrl}
            alt={title}
            width={1280}
            height={720}
            className="aspect-video w-full rounded-none border border-border object-cover"
          />
          {imagePhotographerName && (
            <figcaption className="mt-1 text-right text-xs text-muted-foreground">
              Photo by{" "}
              {imagePhotographerProfileUrl ? (
                <a
                  href={imagePhotographerProfileUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="hover:underline"
                >
                  {imagePhotographerName}
                </a>
              ) : (
                imagePhotographerName
              )}{" "}
              on Unsplash
            </figcaption>
          )}
        </figure>
      )}

      {indexes.length > 0 && (
        <div className="mt-4 grid grid-cols-3 gap-3">
          {indexes.map((index) => {
            const isUp = (index.changePercent ?? 0) >= 0;
            return (
              <div key={index.symbol} className="rounded-none border border-border p-3">
                <p className="text-xs text-muted-foreground">{index.name}</p>
                <p className="font-medium tabular-nums">
                  {index.price != null ? index.price.toFixed(2) : "—"}
                </p>
                {index.changePercent != null && (
                  <p
                    className={`text-xs tabular-nums ${
                      isUp ? "text-[var(--color-chart-1)]" : "text-destructive-text"
                    }`}
                  >
                    {isUp ? "+" : ""}
                    {index.changePercent.toFixed(2)}%
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}

      <div className="prose prose-invert mt-6 max-w-none text-sm leading-relaxed">
        {body
          .split("\n")
          .filter(Boolean)
          .map((paragraph, i) => (
            <p key={i} className="mb-3">
              {paragraph}
            </p>
          ))}
      </div>
    </article>
  );
}
