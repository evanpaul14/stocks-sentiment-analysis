import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import { beforeEach, describe, expect, it, vi } from "vitest";

// Every query module imports the real client, which opens data/app.db. Swap in a fresh
// in-memory database (with the real migrations applied) for each test file run.
vi.mock("@/lib/db/client", async () => {
  const { createTestDb } = await import("@/test/memoryDb");
  return createTestDb();
});

import { sqlite } from "@/lib/db/client";
import { runMigrations } from "./migrate";
import { releaseClaim, tryClaim } from "./queries/jobRunLog";
import * as watchlist from "./queries/watchlistItems";
import * as searchHistory from "./queries/searchHistoryItems";
import { runOnceForDate } from "@/lib/cron/lock";

const migrationFiles = fs
  .readdirSync(path.join(process.cwd(), "lib", "db", "migrations"))
  .filter((f) => f.endsWith(".sql"))
  .sort();

beforeEach(() => {
  vi.spyOn(console, "log").mockImplementation(() => {});
  vi.spyOn(console, "error").mockImplementation(() => {});
  sqlite.exec("DELETE FROM job_run_log; DELETE FROM watchlist_item; DELETE FROM search_history_item;");
});

describe("runMigrations", () => {
  it("applies every migration to an empty database and records each one", () => {
    const db = new Database(":memory:");
    runMigrations(db);
    const applied = db.prepare("SELECT name FROM _migrations ORDER BY name").all() as { name: string }[];
    expect(applied.map((r) => r.name)).toEqual(migrationFiles);
  });

  it("is a no-op the second time", () => {
    const db = new Database(":memory:");
    runMigrations(db);
    const log = vi.mocked(console.log);
    log.mockClear();
    runMigrations(db);
    expect(log).not.toHaveBeenCalled();
  });

  it("ends with the account tables keyed by Supabase text ids, and the old auth tables gone", () => {
    const tables = (
      sqlite.prepare("SELECT name FROM sqlite_master WHERE type = 'table'").all() as { name: string }[]
    ).map((r) => r.name);
    expect(tables).toEqual(expect.arrayContaining(["watchlist_item", "search_history_item", "job_run_log"]));
    expect(tables).not.toContain("user");
    expect(tables).not.toContain("session");
    expect(tables).not.toContain("auth_token");

    const userIdCol = (sqlite.prepare("PRAGMA table_info(watchlist_item)").all() as {
      name: string;
      type: string;
    }[]).find((c) => c.name === "user_id");
    expect(userIdCol?.type).toBe("TEXT");
  });
});

describe("job run claims", () => {
  it("lets exactly one caller claim a (job, date)", () => {
    expect(tryClaim("market-wrap", "2026-12-04")).toBe(true);
    expect(tryClaim("market-wrap", "2026-12-04")).toBe(false);
    expect(tryClaim("market-wrap", "2026-12-05")).toBe(true);
    expect(tryClaim("backfill", "2026-12-04")).toBe(true);
  });

  it("can be re-claimed after release", () => {
    tryClaim("market-wrap", "2026-12-04");
    releaseClaim("market-wrap", "2026-12-04");
    expect(tryClaim("market-wrap", "2026-12-04")).toBe(true);
  });
});

describe("runOnceForDate", () => {
  it("runs the job once per date", async () => {
    const job = vi.fn().mockResolvedValue(undefined);
    await runOnceForDate("job", "2026-12-04", job);
    await runOnceForDate("job", "2026-12-04", job);
    expect(job).toHaveBeenCalledTimes(1);
  });

  it("releases the claim when the job throws, so a retry can run, and never rejects", async () => {
    const failing = vi.fn().mockRejectedValue(new Error("boom"));
    await expect(runOnceForDate("job", "2026-12-04", failing)).resolves.toBeUndefined();

    const retry = vi.fn().mockResolvedValue(undefined);
    await runOnceForDate("job", "2026-12-04", retry);
    expect(retry).toHaveBeenCalledTimes(1);
  });
});

describe("watchlist items", () => {
  it("adds, lists and removes per user", () => {
    watchlist.add("user-a", "AAPL", "Apple");
    watchlist.add("user-a", "MSFT", "Microsoft");
    watchlist.add("user-b", "TSLA", "Tesla");

    expect(watchlist.listForUser("user-a").map((r) => r.symbol).sort()).toEqual(["AAPL", "MSFT"]);
    expect(watchlist.countForUser("user-b")).toBe(1);

    watchlist.remove("user-a", "AAPL");
    expect(watchlist.listForUser("user-a").map((r) => r.symbol)).toEqual(["MSFT"]);
    expect(watchlist.countForUser("user-b")).toBe(1);
  });

  it("ignores a duplicate symbol for the same user", () => {
    expect(watchlist.add("user-a", "AAPL", "Apple").changes).toBe(1);
    expect(watchlist.add("user-a", "AAPL", "Apple Inc").changes).toBe(0);
    expect(watchlist.countForUser("user-a")).toBe(1);
  });

  it("merges local entries idempotently and stops at the cap", () => {
    watchlist.add("user-a", "AAPL", "Apple");
    const local = [
      { symbol: "AAPL", companyName: "Apple" },
      { symbol: "MSFT", companyName: "Microsoft" },
      { symbol: "NVDA", companyName: "NVIDIA" },
      { symbol: "TSLA", companyName: "Tesla" },
    ];
    watchlist.mergeFromLocal("user-a", local, 3);
    expect(watchlist.listForUser("user-a").map((r) => r.symbol).sort()).toEqual(["AAPL", "MSFT", "NVDA"]);

    watchlist.mergeFromLocal("user-a", local, 3);
    expect(watchlist.countForUser("user-a")).toBe(3);
  });

  it("returns 0 for a user with no rows", () => {
    expect(watchlist.countForUser("nobody")).toBe(0);
  });
});

describe("search history items", () => {
  // searched_at has one-second resolution, so pin distinct timestamps on the rows written so far.
  function backdate() {
    sqlite.exec(
      "UPDATE search_history_item SET searched_at = datetime('2026-01-01', '+' || id || ' seconds')"
    );
  }

  it("lists newest first, per user", () => {
    searchHistory.record("user-a", "apple");
    backdate();
    searchHistory.record("user-a", "tesla");
    backdate();
    searchHistory.record("user-b", "nvidia");
    expect(searchHistory.listForUser("user-a").map((r) => r.query)).toEqual(["tesla", "apple"]);
    expect(searchHistory.listForUser("user-b").map((r) => r.query)).toEqual(["nvidia"]);
  });

  it("moves a repeated query to the front instead of duplicating it", () => {
    for (const q of ["apple", "tesla", "apple"]) {
      searchHistory.record("user-a", q);
      backdate();
    }
    expect(searchHistory.listForUser("user-a").map((r) => r.query)).toEqual(["apple", "tesla"]);
  });

  it("trims to the newest `limit` entries", () => {
    for (let i = 0; i < 10; i++) {
      searchHistory.record("user-a", `q${i}`);
      backdate();
    }
    expect(searchHistory.listForUser("user-a", 100).map((r) => r.query)).toEqual(
      ["q9", "q8", "q7", "q6", "q5", "q4", "q3", "q2"]
    );
  });

  it("trims to the newest entries even when they share a timestamp", () => {
    // Real use: several searches within one second all get the same searched_at.
    for (let i = 0; i < 10; i++) searchHistory.record("user-a", `q${i}`);
    const kept = searchHistory.listForUser("user-a", 100).map((r) => r.query);
    expect(kept).toHaveLength(8);
    expect(kept).toContain("q9");
    expect(kept).not.toContain("q0");
  });
});
