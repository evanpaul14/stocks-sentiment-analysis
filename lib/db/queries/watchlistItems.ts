import { and, count, desc, eq } from "drizzle-orm";
import { db } from "../client";
import { watchlistItem } from "../schema";

export function listForUser(userId: string) {
  return db.query.watchlistItem.findMany({
    where: eq(watchlistItem.userId, userId),
    orderBy: desc(watchlistItem.addedAt),
  }).sync();
}

export function countForUser(userId: string): number {
  return (
    db
      .select({ n: count() })
      .from(watchlistItem)
      .where(eq(watchlistItem.userId, userId))
      .get()?.n ?? 0
  );
}

export function add(userId: string, symbol: string, companyName: string) {
  return db
    .insert(watchlistItem)
    .values({ userId, symbol, companyName })
    .onConflictDoNothing({
      target: [watchlistItem.userId, watchlistItem.symbol],
    })
    .run();
}

export function remove(userId: string, symbol: string) {
  return db
    .delete(watchlistItem)
    .where(
      and(eq(watchlistItem.userId, userId), eq(watchlistItem.symbol, symbol))
    )
    .run();
}

export interface LocalWatchlistEntry {
  symbol: string;
  companyName: string;
}

/** Idempotent bulk upsert used for the one-time localStorage->account merge on login.
 * Stops adding once the account holds `maxItems` rows. */
export function mergeFromLocal(
  userId: string,
  entries: LocalWatchlistEntry[],
  maxItems: number
) {
  let total = countForUser(userId);
  for (const entry of entries) {
    if (total >= maxItems) break;
    total += add(userId, entry.symbol, entry.companyName).changes;
  }
}
