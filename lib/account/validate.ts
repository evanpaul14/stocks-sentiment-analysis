import { isPlausibleSymbol } from "@/lib/utils/tickers";

/** Most watchlist rows one account may hold. */
export const MAX_WATCHLIST_ITEMS = 100;
/** Search history kept per account (older entries are trimmed on write). */
export const MAX_SEARCH_HISTORY_ITEMS = 8;

const MAX_COMPANY_NAME_LENGTH = 200;
const MAX_SEARCH_QUERY_LENGTH = 100;

export interface WatchlistEntryInput {
  symbol: string;
  companyName: string;
}

/** Validates and normalizes a client-supplied watchlist entry; null if it isn't one. */
export function parseWatchlistEntry(value: unknown): WatchlistEntryInput | null {
  if (typeof value !== "object" || value === null) return null;
  const { symbol, companyName } = value as Record<string, unknown>;
  if (typeof symbol !== "string" || typeof companyName !== "string") return null;

  const normalizedSymbol = symbol.trim().toUpperCase();
  const normalizedName = companyName.trim();
  if (!isPlausibleSymbol(normalizedSymbol)) return null;
  if (!normalizedName || normalizedName.length > MAX_COMPANY_NAME_LENGTH) return null;
  return { symbol: normalizedSymbol, companyName: normalizedName };
}

/** Validates and normalizes a client-supplied search history term; null if it isn't one. */
export function parseSearchQuery(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const query = value.trim();
  if (!query || query.length > MAX_SEARCH_QUERY_LENGTH) return null;
  return query;
}
