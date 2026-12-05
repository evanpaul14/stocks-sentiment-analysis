import { NextResponse, type NextRequest } from "next/server";
import { getCurrentUserId } from "@/lib/auth/currentUser";
import { withRateLimit } from "@/lib/ratelimit/withRateLimit";
import {
  MAX_SEARCH_HISTORY_ITEMS,
  MAX_WATCHLIST_ITEMS,
  parseSearchQuery,
  parseWatchlistEntry,
  type WatchlistEntryInput,
} from "@/lib/account/validate";
import * as watchlistItems from "@/lib/db/queries/watchlistItems";
import * as searchHistoryItems from "@/lib/db/queries/searchHistoryItems";

export const dynamic = "force-dynamic";

/** One-time merge of a device's localStorage watchlist/search history into the account on login. Idempotent — safe to retry. */
export const POST = withRateLimit(
  { routeName: "merge-local-data", limit: 10, windowMs: 60_000 },
  async (request: NextRequest) => {
    const userId = await getCurrentUserId(request);
    if (!userId) return NextResponse.json({ error: "unauthenticated" }, { status: 401 });

    const body = await request.json().catch(() => null);

    // Invalid entries are dropped rather than failing the whole merge; the inputs are
    // capped before any DB work so an oversized body can't fan out into thousands of writes.
    const watchlist: WatchlistEntryInput[] = Array.isArray(body?.watchlist)
      ? body.watchlist
          .slice(0, MAX_WATCHLIST_ITEMS)
          .map(parseWatchlistEntry)
          .filter((e: WatchlistEntryInput | null): e is WatchlistEntryInput => e !== null)
      : [];

    // Local history is newest-first; record() moves each term to the front, so replay
    // oldest-first to keep the same order in the account.
    const searchHistory: string[] = Array.isArray(body?.searchHistory)
      ? body.searchHistory
          .slice(0, MAX_SEARCH_HISTORY_ITEMS)
          .map(parseSearchQuery)
          .filter((q: string | null): q is string => q !== null)
          .reverse()
      : [];

    if (watchlist.length > 0) {
      watchlistItems.mergeFromLocal(userId, watchlist, MAX_WATCHLIST_ITEMS);
    }
    if (searchHistory.length > 0) await searchHistoryItems.mergeFromLocal(userId, searchHistory);

    return new NextResponse(null, { status: 204 });
  }
);
