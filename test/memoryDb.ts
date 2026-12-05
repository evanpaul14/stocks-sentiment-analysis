import Database from "better-sqlite3";
import { drizzle } from "drizzle-orm/better-sqlite3";
import * as schema from "@/lib/db/schema";
import { runMigrations } from "@/lib/db/migrate";

/**
 * A fresh in-memory SQLite database with every real migration applied, shaped like
 * `lib/db/client`'s exports. Use it from a `vi.mock("@/lib/db/client", ...)` factory so
 * query modules run their real SQL without touching `data/app.db`.
 */
export function createTestDb() {
  const sqlite = new Database(":memory:");
  sqlite.pragma("foreign_keys = ON");
  runMigrations(sqlite);
  return { sqlite, db: drizzle(sqlite, { schema }) };
}
