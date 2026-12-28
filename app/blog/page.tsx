import type { Metadata } from "next";
import type { CSSProperties } from "react";
import Link from "next/link";
import { getAllBlogPosts } from "@/lib/blog/posts";
import { SEO_SENTIMENT_COMPANIES, companySlug, displayTicker } from "@/lib/utils/tickers";
import { formatLongDate } from "@/lib/utils/dates";

export const metadata: Metadata = {
  title: "Blog — Stock Sentiment",
  description: "Product updates and explainers from the Stock Sentiment team.",
  alternates: { canonical: "/blog" },
};

export default function BlogIndexPage() {
  const posts = getAllBlogPosts();

  return (
    <main className="mx-auto max-w-2xl px-4 py-10">
      <h1 className="mb-6 page-title">Blog</h1>

      <section className="mb-10">
        <h2 className="mb-3 section-title">Stock sentiment reports</h2>
        <ul className="flex flex-wrap gap-2">
          {SEO_SENTIMENT_COMPANIES.map((company) => (
            <li key={company.ticker}>
              <Link
                href={`/blog/${companySlug(company.companyName)}`}
                className="chip block px-3 py-1.5 text-xs"
              >
                {company.companyName} ({displayTicker(company)})
              </Link>
            </li>
          ))}
        </ul>
      </section>

      {posts.length === 0 ? (
        <p className="text-sm text-muted-foreground">No posts published yet.</p>
      ) : (
        <ul className="space-y-3">
          {posts.map((post, index) => (
            <li key={post.slug}>
              <Link
                href={`/blog/${post.slug}`}
                className="ticket-row block p-4"
                style={{ "--i": index } as CSSProperties}
              >
                <h2 className="section-title">{post.frontmatter.title}</h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  {post.frontmatter.description}
                </p>
                <p className="mt-1 text-xs text-muted-foreground">
                  {formatLongDate(post.frontmatter.publishedAt)}
                  {" · "}
                  {post.frontmatter.author}
                </p>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </main>
  );
}
