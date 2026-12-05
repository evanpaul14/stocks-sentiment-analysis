const DEV_FALLBACK = "http://localhost:3000";

let warnedMissing = false;

/**
 * The site's absolute origin (no trailing slash), from SITE_BASE_URL. Every canonical,
 * JSON-LD, sitemap, email and IndexNow URL is built from this so they can't disagree.
 *
 * Falls back to localhost rather than throwing: CI runs `next build` without SITE_BASE_URL
 * (only NEXT_PUBLIC_* are passed there), and a build-time throw would fail the deploy. A
 * missing value at production runtime is logged once instead. The old per-file fallbacks
 * mixed localhost with "", and "" produced relative URLs in JSON-LD and emails.
 */
export function siteBaseUrl(): string {
  const raw = process.env.SITE_BASE_URL?.trim();
  if (raw) return raw.replace(/\/+$/, "");
  if (process.env.NODE_ENV === "production" && !warnedMissing) {
    warnedMissing = true;
    console.warn(`[site] SITE_BASE_URL is not set; using ${DEV_FALLBACK}`);
  }
  return DEV_FALLBACK;
}
