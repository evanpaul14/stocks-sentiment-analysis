import type { Metadata } from "next";
import { SearchBar } from "@/components/search/SearchBar";
import { PanelSwitcher } from "@/components/home/PanelSwitcher";
import { PopularSentimentTickers } from "@/components/home/PopularSentimentTickers";
import { SentimentEngineSection } from "@/components/home/SentimentEngineSection";

export const metadata: Metadata = {
  alternates: { canonical: "/" },
};

export default function Home() {
  return (
    <>
      <PopularSentimentTickers />
      <main className="grid grid-cols-1 lg:min-h-[calc(100vh-7rem)] lg:grid-cols-[1.35fr_1fr]">
        <div className="flex flex-col justify-center gap-6 px-4 py-14 sm:px-6 lg:px-10">
          <h1 className="hero-title">Read the market&rsquo;s mood</h1>
          <p className="max-w-md text-lg text-muted-foreground">
            Real-time prices and AI-powered news sentiment for any stock.
          </p>
          <SearchBar large className="max-w-xl" />
        </div>

        <div className="flex items-center justify-center bg-[var(--cobalt)] px-4 py-14 sm:px-6">
          <PanelSwitcher />
        </div>
      </main>

      <div className="flex justify-center border-t border-border">
        <SentimentEngineSection />
      </div>
    </>
  );
}
