import type { Metadata } from "next";
import { Anybody, Hanken_Grotesk } from "next/font/google";
import { Header } from "@/components/layout/Header";
import { PageWipe } from "@/components/motion/PageWipe";
import { Footer } from "@/components/layout/Footer";
import { AnalyticsProvider } from "@/components/analytics/AnalyticsProvider";
import { JsonLd } from "@/lib/seo/JsonLd";
import { organizationJsonLd, websiteJsonLd } from "@/lib/seo/structuredData";
import "./globals.css";
import { siteBaseUrl } from "@/lib/seo/siteUrl";

const fontDisplay = Anybody({
  variable: "--font-display",
  subsets: ["latin"],
  // The width axis drives the stretch on selected menu items and tickers.
  axes: ["wdth"],
});

const fontBody = Hanken_Grotesk({
  variable: "--font-body",
  subsets: ["latin"],
});

const baseUrl = siteBaseUrl();
const defaultTitle = "Stock Sentiment — Real-Time Prices & AI News Sentiment";
const defaultDescription =
  "Real-time stock prices, historical charts, and AI-powered news sentiment analysis for any public company.";

export const metadata: Metadata = {
  metadataBase: new URL(baseUrl),
  title: {
    default: defaultTitle,
    template: "%s",
  },
  description: defaultDescription,
  alternates: { canonical: "/" },
  openGraph: {
    title: defaultTitle,
    description: defaultDescription,
    url: "/",
    siteName: "Stock Sentiment",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: defaultTitle,
    description: defaultDescription,
  },
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${fontDisplay.variable} ${fontBody.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">
        <JsonLd data={organizationJsonLd()} />
        <JsonLd data={websiteJsonLd()} />
        {/* Hidden until focused: the first Tab stop on every page. */}
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-50 focus:bg-background focus:px-3 focus:py-2 focus:text-sm"
        >
          Skip to content
        </a>
        <Header />
        {/* tabIndex -1 lets the skip link move focus here, not just scroll. */}
        <div id="main-content" tabIndex={-1} className="flex-1 outline-none">
          {children}
        </div>
        <Footer />
        <PageWipe />
        <AnalyticsProvider />
      </body>
    </html>
  );
}
