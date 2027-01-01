export interface MenuItem {
  href: string;
  label: string;
  description: string;
  /** Candle heights (0-1) drawn on the ticket while this item is selected. */
  shape: number[];
}

export const MAIN_ITEMS: MenuItem[] = [
  { href: "/", label: "Home", description: "Look up any stock by ticker or company name.", shape: [0.3, 0.45, 0.4, 0.6, 0.55, 0.7, 0.65] },
  { href: "/watchlist", label: "Watchlist", description: "The stocks you saved, with prices that keep updating.", shape: [0.5, 0.55, 0.5, 0.6, 0.55, 0.6, 0.65] },
  { href: "/trending", label: "Trending", description: "What StockTwits and Reddit are talking about right now.", shape: [0.15, 0.2, 0.3, 0.45, 0.65, 0.85, 1] },
  { href: "/market-summary", label: "Market summary", description: "The day's market in plain English.", shape: [0.7, 0.4, 0.6, 0.3, 0.5, 0.8, 0.6] },
  { href: "/blog", label: "Blog", description: "Sentiment write-ups and how the scoring works.", shape: [0.9, 0.7, 0.75, 0.5, 0.55, 0.35, 0.4] },
];
export const ACCOUNT_ITEM: MenuItem = { href: "/account", label: "Account", description: "Your email settings and saved data.", shape: [0.4, 0.4, 0.5, 0.5, 0.6, 0.6, 0.7] };
export const SIGNED_OUT_ITEMS: MenuItem[] = [
  { href: "/login", label: "Sign in", description: "Keep your watchlist and searches on every device.", shape: [0.2, 0.5, 0.3, 0.6, 0.4, 0.8, 0.9] },
  { href: "/signup", label: "Sign up", description: "Create an account to save stocks and search without the daily limit.", shape: [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1] },
];
