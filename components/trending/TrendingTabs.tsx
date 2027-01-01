"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { TrendingSource } from "@/lib/trending/getTrendingSourceData";

const TABS: Array<{ source: TrendingSource; label: string }> = [
  { source: "stocktwits", label: "StockTwits" },
  { source: "reddit", label: "Reddit" },
  { source: "volume", label: "Volume" },
];

export function TrendingTabs({ active }: { active?: TrendingSource }) {
  const pathname = usePathname();
  const isAll = pathname === "/trending";

  return (
    <nav aria-label="Trending sources" className="mb-6 flex border-b-2 border-primary">
      <TabLink href="/trending" label="All" isActive={isAll} />
      {TABS.map((tab) => (
        <TabLink
          key={tab.source}
          href={`/trending/${tab.source}`}
          label={tab.label}
          isActive={active === tab.source}
        />
      ))}
    </nav>
  );
}

function TabLink({ href, label, isActive }: { href: string; label: string; isActive: boolean }) {
  return (
    <Link
      href={href}
      aria-current={isActive ? "page" : undefined}
      className={`px-3 py-2 text-sm font-semibold sm:px-4 transition-colors duration-150 ${
        isActive
          ? "bg-primary text-primary-foreground"
          : "text-muted-foreground hover:bg-muted hover:text-foreground"
      }`}
    >
      {label}
    </Link>
  );
}
