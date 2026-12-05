import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { getLimiter } from "./tokenBucket";
import { getClientIp, withRateLimit } from "./withRateLimit";
import { ANON_SEARCH_LIMIT, recordAnonSearch } from "./anonSearchLimit";

// Limiters and anon-search usage are module-level singletons, so each test uses its own
// route name / IP to stay independent of the others.

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date("2026-01-01T00:00:00Z"));
});
afterEach(() => {
  vi.useRealTimers();
});

function requestFrom(forwardedFor?: string) {
  const headers = new Headers();
  if (forwardedFor) headers.set("x-forwarded-for", forwardedFor);
  return new NextRequest("http://localhost/api/test", { headers });
}

describe("getLimiter / token bucket", () => {
  it("returns the same limiter for the same route and quota", () => {
    expect(getLimiter("same", 5, 1000)).toBe(getLimiter("same", 5, 1000));
    expect(getLimiter("same", 5, 1000)).not.toBe(getLimiter("same", 6, 1000));
  });

  it("allows `limit` requests, then rejects", () => {
    const limiter = getLimiter("burst", 3, 60_000);
    expect([1, 2, 3, 4].map(() => limiter.consume("ip"))).toEqual([true, true, true, false]);
  });

  it("refills gradually over the window", () => {
    const limiter = getLimiter("refill", 2, 60_000);
    limiter.consume("ip");
    limiter.consume("ip");
    expect(limiter.consume("ip")).toBe(false);

    vi.advanceTimersByTime(29_000); // not quite one token (30s per token)
    expect(limiter.consume("ip")).toBe(false);
    vi.advanceTimersByTime(1_000);
    expect(limiter.consume("ip")).toBe(true);
    expect(limiter.consume("ip")).toBe(false);
  });

  it("never refills beyond the limit", () => {
    const limiter = getLimiter("cap", 2, 1000);
    limiter.consume("ip");
    vi.advanceTimersByTime(60_000);
    expect([1, 2, 3].map(() => limiter.consume("ip"))).toEqual([true, true, false]);
  });

  it("tracks keys independently", () => {
    const limiter = getLimiter("keys", 1, 60_000);
    expect(limiter.consume("a")).toBe(true);
    expect(limiter.consume("a")).toBe(false);
    expect(limiter.consume("b")).toBe(true);
  });
});

describe("getClientIp", () => {
  it("uses the last X-Forwarded-For entry (the one the proxy appended)", () => {
    expect(getClientIp(requestFrom("6.6.6.6, 10.0.0.1, 203.0.113.7"))).toBe("203.0.113.7");
  });

  it("handles a single address", () => {
    expect(getClientIp(requestFrom("203.0.113.7"))).toBe("203.0.113.7");
  });

  it("returns 'unknown' when the header is missing or its last entry is empty", () => {
    expect(getClientIp(requestFrom())).toBe("unknown");
    expect(getClientIp(requestFrom("203.0.113.7, "))).toBe("unknown");
  });
});

describe("withRateLimit", () => {
  it("passes requests and context through until the quota is spent, then returns 429", async () => {
    const handler = vi.fn(async () => new Response("ok"));
    const route = withRateLimit<{ params: string }>(
      { routeName: "wrapped", limit: 2, windowMs: 60_000 },
      handler
    );

    expect((await route(requestFrom("1.1.1.1"), { params: "x" })).status).toBe(200);
    expect((await route(requestFrom("1.1.1.1"), { params: "x" })).status).toBe(200);
    const limited = await route(requestFrom("1.1.1.1"), { params: "x" });

    expect(limited.status).toBe(429);
    expect(await limited.json()).toEqual({ error: "Too many requests" });
    expect(handler).toHaveBeenCalledTimes(2);
    expect(handler).toHaveBeenCalledWith(expect.any(NextRequest), { params: "x" });
  });

  it("keys the quota by client IP", async () => {
    const route = withRateLimit(
      { routeName: "per-ip", limit: 1, windowMs: 60_000 },
      async () => new Response("ok")
    );
    expect((await route(requestFrom("1.1.1.1"), undefined)).status).toBe(200);
    expect((await route(requestFrom("1.1.1.1"), undefined)).status).toBe(429);
    expect((await route(requestFrom("2.2.2.2"), undefined)).status).toBe(200);
  });

  it("can't be dodged by spoofing earlier X-Forwarded-For entries", async () => {
    const route = withRateLimit(
      { routeName: "spoof", limit: 1, windowMs: 60_000 },
      async () => new Response("ok")
    );
    expect((await route(requestFrom("9.9.9.1, 1.1.1.1"), undefined)).status).toBe(200);
    expect((await route(requestFrom("9.9.9.2, 1.1.1.1"), undefined)).status).toBe(429);
  });
});

describe("recordAnonSearch", () => {
  const symbols = (n: number) => Array.from({ length: n }, (_, i) => `SYM${i}`);

  it("allows up to the limit of distinct symbols, then blocks new ones", () => {
    for (const symbol of symbols(ANON_SEARCH_LIMIT)) {
      expect(recordAnonSearch("10.0.0.1", symbol).limited).toBe(false);
    }
    expect(recordAnonSearch("10.0.0.1", "ONEMORE")).toEqual({
      used: ANON_SEARCH_LIMIT,
      limit: ANON_SEARCH_LIMIT,
      limited: true,
    });
  });

  it("doesn't charge for revisiting an already-viewed symbol, case-insensitively", () => {
    for (const symbol of symbols(ANON_SEARCH_LIMIT)) recordAnonSearch("10.0.0.2", symbol);
    expect(recordAnonSearch("10.0.0.2", "sym3").limited).toBe(false);
    expect(recordAnonSearch("10.0.0.2", "SYM0").used).toBe(ANON_SEARCH_LIMIT);
  });

  it("frees quota after the 24h window", () => {
    for (const symbol of symbols(ANON_SEARCH_LIMIT)) recordAnonSearch("10.0.0.3", symbol);
    expect(recordAnonSearch("10.0.0.3", "LATER").limited).toBe(true);
    vi.advanceTimersByTime(24 * 60 * 60 * 1000 + 1);
    expect(recordAnonSearch("10.0.0.3", "LATER")).toEqual({
      used: 1,
      limit: ANON_SEARCH_LIMIT,
      limited: false,
    });
  });

  it("counts each IP separately", () => {
    for (const symbol of symbols(ANON_SEARCH_LIMIT)) recordAnonSearch("10.0.0.4", symbol);
    expect(recordAnonSearch("10.0.0.5", "AAPL").limited).toBe(false);
  });
});
