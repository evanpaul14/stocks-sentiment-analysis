import { NextResponse, type NextRequest } from "next/server";
import { getCurrentUserId } from "@/lib/auth/currentUser";
import { withRateLimit } from "@/lib/ratelimit/withRateLimit";
import { MAX_WATCHLIST_ITEMS, parseWatchlistEntry } from "@/lib/account/validate";
import * as watchlistItems from "@/lib/db/queries/watchlistItems";

export const dynamic = "force-dynamic";

export const GET = withRateLimit(
  { routeName: "watchlist-read", limit: 60, windowMs: 60_000 },
  async (request: NextRequest) => {
    const userId = await getCurrentUserId(request);
    if (!userId) return NextResponse.json({ error: "unauthenticated" }, { status: 401 });

    const entries = await watchlistItems.listForUser(userId);
    return NextResponse.json({ entries });
  }
);

export const POST = withRateLimit(
  { routeName: "watchlist-write", limit: 60, windowMs: 60_000 },
  async (request: NextRequest) => {
    const userId = await getCurrentUserId(request);
    if (!userId) return NextResponse.json({ error: "unauthenticated" }, { status: 401 });

    const entry = parseWatchlistEntry(await request.json().catch(() => null));
    if (!entry) {
      return NextResponse.json(
        { error: "A valid symbol and companyName are required" },
        { status: 400 }
      );
    }

    if (watchlistItems.countForUser(userId) >= MAX_WATCHLIST_ITEMS) {
      return NextResponse.json(
        { error: `Watchlist is limited to ${MAX_WATCHLIST_ITEMS} stocks` },
        { status: 409 }
      );
    }

    watchlistItems.add(userId, entry.symbol, entry.companyName);
    return new NextResponse(null, { status: 204 });
  }
);
