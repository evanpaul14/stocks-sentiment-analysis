import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  addToWatchlist,
  clearLocalWatchlist,
  isInWatchlist,
  readWatchlist,
  removeFromWatchlist,
  subscribeToWatchlist,
  updateWatchlistPrices,
} from "./storage";
import {
  clearLocalHistory,
  readHistory,
  recordSearch,
  subscribeToHistory,
  writeHistory,
} from "@/lib/searchHistory/storage";

// Minimal browser globals: a Map-backed localStorage and an EventTarget for `window`.
function installBrowserGlobals() {
  const store = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
  });
  vi.stubGlobal("window", new EventTarget());
  return store;
}

let store: Map<string, string>;
beforeEach(() => {
  store = installBrowserGlobals();
});

describe("local watchlist", () => {
  const apple = { symbol: "AAPL", companyName: "Apple", lastPrice: 190, lastChangePercent: 1.2 };

  it("adds an entry with a timestamp and ignores duplicates", () => {
    addToWatchlist(apple);
    addToWatchlist({ ...apple, companyName: "Apple again" });
    const list = readWatchlist();
    expect(list).toHaveLength(1);
    expect(list[0]).toMatchObject(apple);
    expect(Date.parse(list[0].addedAt)).not.toBeNaN();
    expect(isInWatchlist("AAPL")).toBe(true);
  });

  it("removes an entry", () => {
    addToWatchlist(apple);
    addToWatchlist({ ...apple, symbol: "MSFT" });
    removeFromWatchlist("AAPL");
    expect(readWatchlist().map((e) => e.symbol)).toEqual(["MSFT"]);
    expect(isInWatchlist("AAPL")).toBe(false);
  });

  it("returns the same array reference while storage is unchanged (useSyncExternalStore)", () => {
    addToWatchlist(apple);
    expect(readWatchlist()).toBe(readWatchlist());
  });

  it("treats corrupt or non-array storage as empty", () => {
    store.set("ssa_watchlist_v1", "{not json");
    expect(readWatchlist()).toEqual([]);
    store.set("ssa_watchlist_v1", '{"symbol":"AAPL"}');
    expect(readWatchlist()).toEqual([]);
  });

  it("updates prices, keeping the old value where the update is null", () => {
    addToWatchlist(apple);
    addToWatchlist({ ...apple, symbol: "MSFT", lastPrice: 400 });
    updateWatchlistPrices(
      new Map([["AAPL", { price: 195, changePercent: null }]])
    );
    const [aapl, msft] = readWatchlist();
    expect(aapl).toMatchObject({ lastPrice: 195, lastChangePercent: 1.2 });
    expect(msft.lastPrice).toBe(400);
  });

  it("notifies subscribers on change and stops after unsubscribing", () => {
    const listener = vi.fn();
    const unsubscribe = subscribeToWatchlist(listener);
    addToWatchlist(apple);
    clearLocalWatchlist();
    expect(listener).toHaveBeenCalledTimes(2);
    expect(readWatchlist()).toEqual([]);

    unsubscribe();
    addToWatchlist(apple);
    expect(listener).toHaveBeenCalledTimes(2);
  });

  it("degrades silently when localStorage throws", () => {
    vi.stubGlobal("localStorage", {
      getItem: () => {
        throw new Error("SecurityError");
      },
      setItem: () => {
        throw new Error("QuotaExceededError");
      },
      removeItem: () => {
        throw new Error("SecurityError");
      },
    });
    expect(readWatchlist()).toEqual([]);
    expect(() => addToWatchlist(apple)).not.toThrow();
    expect(() => clearLocalWatchlist()).not.toThrow();
  });
});

describe("local search history", () => {
  it("puts the newest search first and de-duplicates case-insensitively", () => {
    recordSearch("apple");
    recordSearch("tesla");
    recordSearch("  APPLE ");
    expect(readHistory()).toEqual(["APPLE", "tesla"]);
  });

  it("ignores blank searches", () => {
    recordSearch("   ");
    expect(readHistory()).toEqual([]);
  });

  it("keeps at most 8 entries", () => {
    for (let i = 0; i < 12; i++) recordSearch(`q${i}`);
    expect(readHistory()).toEqual(["q11", "q10", "q9", "q8", "q7", "q6", "q5", "q4"]);
    writeHistory(Array.from({ length: 20 }, (_, i) => `w${i}`));
    expect(readHistory()).toHaveLength(8);
  });

  it("drops non-string entries from storage", () => {
    store.set("ssa_recent_searches_v1", JSON.stringify(["apple", 3, null, "tesla"]));
    expect(readHistory()).toEqual(["apple", "tesla"]);
  });

  it("notifies subscribers and clears", () => {
    const listener = vi.fn();
    subscribeToHistory(listener);
    recordSearch("apple");
    clearLocalHistory();
    expect(listener).toHaveBeenCalledTimes(2);
    expect(readHistory()).toEqual([]);
  });
});
