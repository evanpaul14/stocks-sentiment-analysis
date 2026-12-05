import { NextResponse, type NextRequest } from "next/server";
import { getCurrentUserId } from "@/lib/auth/currentUser";
import { withRateLimit } from "@/lib/ratelimit/withRateLimit";
import { parseSearchQuery } from "@/lib/account/validate";
import * as searchHistoryItems from "@/lib/db/queries/searchHistoryItems";

export const dynamic = "force-dynamic";

export const GET = withRateLimit(
  { routeName: "search-history-read", limit: 60, windowMs: 60_000 },
  async (request: NextRequest) => {
    const userId = await getCurrentUserId(request);
    if (!userId) return NextResponse.json({ error: "unauthenticated" }, { status: 401 });

    const entries = await searchHistoryItems.listForUser(userId);
    return NextResponse.json({ queries: entries.map((e) => e.query) });
  }
);

export const POST = withRateLimit(
  { routeName: "search-history-write", limit: 60, windowMs: 60_000 },
  async (request: NextRequest) => {
    const userId = await getCurrentUserId(request);
    if (!userId) return NextResponse.json({ error: "unauthenticated" }, { status: 401 });

    const body = await request.json().catch(() => null);
    const query = parseSearchQuery(body?.query);
    if (!query) return NextResponse.json({ error: "A valid query is required" }, { status: 400 });

    await searchHistoryItems.record(userId, query);
    return new NextResponse(null, { status: 204 });
  }
);
