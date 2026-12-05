import { NextResponse, type NextRequest } from "next/server";
import { getCurrentUserId } from "@/lib/auth/currentUser";
import { withRateLimit } from "@/lib/ratelimit/withRateLimit";
import { isPlausibleSymbol } from "@/lib/utils/tickers";
import * as watchlistItems from "@/lib/db/queries/watchlistItems";

export const dynamic = "force-dynamic";

async function handler(
  request: NextRequest,
  context: { params: Promise<{ symbol: string }> }
) {
  const userId = await getCurrentUserId(request);
  if (!userId) return NextResponse.json({ error: "unauthenticated" }, { status: 401 });

  const symbol = (await context.params).symbol.trim().toUpperCase();
  if (!isPlausibleSymbol(symbol)) {
    return NextResponse.json({ error: "Invalid symbol" }, { status: 400 });
  }

  watchlistItems.remove(userId, symbol);
  return new NextResponse(null, { status: 204 });
}

export const DELETE = withRateLimit(
  { routeName: "watchlist-write", limit: 60, windowMs: 60_000 },
  handler as (request: NextRequest, context: unknown) => Promise<Response>
);
