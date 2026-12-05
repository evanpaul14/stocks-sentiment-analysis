import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TtlCache } from "./memory";

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date("2026-01-01T00:00:00Z"));
});
afterEach(() => {
  vi.useRealTimers();
});

describe("TtlCache get/set", () => {
  it("returns a value until its TTL has passed, then forgets it", () => {
    const cache = new TtlCache<string>(1000);
    cache.set("a", "one");
    vi.advanceTimersByTime(1000);
    expect(cache.get("a")).toBe("one");
    vi.advanceTimersByTime(1);
    expect(cache.get("a")).toBeUndefined();
  });

  it("restarts the TTL when a key is set again", () => {
    const cache = new TtlCache<string>(1000);
    cache.set("a", "one");
    vi.advanceTimersByTime(800);
    cache.set("a", "two");
    vi.advanceTimersByTime(800);
    expect(cache.get("a")).toBe("two");
  });

  it("can cache falsy values other than undefined", () => {
    const cache = new TtlCache<string | null | number>(1000);
    cache.set("null", null);
    cache.set("zero", 0);
    expect(cache.get("null")).toBeNull();
    expect(cache.get("zero")).toBe(0);
  });

  it("deletes a key", () => {
    const cache = new TtlCache<string>(1000);
    cache.set("a", "one");
    cache.delete("a");
    expect(cache.get("a")).toBeUndefined();
  });
});

describe("TtlCache eviction", () => {
  it("evicts the oldest entry once maxEntries is reached", () => {
    const cache = new TtlCache<number>(60_000, 2);
    cache.set("a", 1);
    cache.set("b", 2);
    cache.set("c", 3);
    expect(cache.get("a")).toBeUndefined();
    expect(cache.get("b")).toBe(2);
    expect(cache.get("c")).toBe(3);
  });

  it("treats a re-set key as newest, so it survives the next eviction", () => {
    const cache = new TtlCache<number>(60_000, 2);
    cache.set("a", 1);
    cache.set("b", 2);
    cache.set("a", 10);
    cache.set("c", 3);
    expect(cache.get("a")).toBe(10);
    expect(cache.get("b")).toBeUndefined();
  });

  it("does not evict when overwriting a key at capacity", () => {
    const cache = new TtlCache<number>(60_000, 2);
    cache.set("a", 1);
    cache.set("b", 2);
    cache.set("b", 20);
    expect(cache.get("a")).toBe(1);
    expect(cache.get("b")).toBe(20);
  });
});

describe("TtlCache getOrCompute", () => {
  it("computes on a miss and serves the cached value after", async () => {
    const cache = new TtlCache<string>(1000);
    const compute = vi.fn().mockResolvedValue("value");
    expect(await cache.getOrCompute("k", compute)).toBe("value");
    expect(await cache.getOrCompute("k", compute)).toBe("value");
    expect(compute).toHaveBeenCalledTimes(1);
  });

  it("shares one in-flight compute between concurrent misses", async () => {
    const cache = new TtlCache<string>(1000);
    let resolve!: (v: string) => void;
    const compute = vi.fn(() => new Promise<string>((r) => (resolve = r)));

    const first = cache.getOrCompute("k", compute);
    const second = cache.getOrCompute("k", compute);
    resolve("shared");

    expect(await Promise.all([first, second])).toEqual(["shared", "shared"]);
    expect(compute).toHaveBeenCalledTimes(1);
  });

  it("does not cache a failure, and lets the next call retry", async () => {
    const cache = new TtlCache<string>(1000);
    const compute = vi
      .fn<() => Promise<string>>()
      .mockRejectedValueOnce(new Error("upstream down"))
      .mockResolvedValueOnce("recovered");

    await expect(cache.getOrCompute("k", compute)).rejects.toThrow("upstream down");
    expect(await cache.getOrCompute("k", compute)).toBe("recovered");
    expect(compute).toHaveBeenCalledTimes(2);
  });

  it("recomputes once the cached value expires", async () => {
    const cache = new TtlCache<number>(1000);
    let n = 0;
    const compute = async () => ++n;
    expect(await cache.getOrCompute("k", compute)).toBe(1);
    vi.advanceTimersByTime(1001);
    expect(await cache.getOrCompute("k", compute)).toBe(2);
  });
});
