import { describe, expect, it, vi } from "vitest";
import { envNumber } from "./env";
import { escapeHtml } from "./html";
import { siteBaseUrl } from "@/lib/seo/siteUrl";
import { cn } from "@/lib/utils";

describe("escapeHtml", () => {
  it("escapes every HTML-significant character", () => {
    expect(escapeHtml(`<a href="x" title='y'>Tom & Jerry</a>`)).toBe(
      "&lt;a href=&quot;x&quot; title=&#39;y&#39;&gt;Tom &amp; Jerry&lt;/a&gt;"
    );
  });

  it("does not double-escape when only text is present", () => {
    expect(escapeHtml("plain text")).toBe("plain text");
  });
});

describe("envNumber", () => {
  it("returns the fallback when unset or blank", () => {
    vi.stubEnv("TEST_ENV_UNSET", undefined);
    vi.stubEnv("TEST_ENV_BLANK", "   ");
    expect(envNumber("TEST_ENV_UNSET", 42)).toBe(42);
    expect(envNumber("TEST_ENV_BLANK", 42)).toBe(42);
  });

  it("parses numeric values, including zero and decimals", () => {
    vi.stubEnv("TEST_ENV_NUM", "30");
    vi.stubEnv("TEST_ENV_ZERO", "0");
    vi.stubEnv("TEST_ENV_DEC", "1.5");
    expect(envNumber("TEST_ENV_NUM", 1)).toBe(30);
    expect(envNumber("TEST_ENV_ZERO", 1)).toBe(0);
    expect(envNumber("TEST_ENV_DEC", 1)).toBe(1.5);
  });

  it("falls back on a non-numeric value and warns only once", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubEnv("TEST_ENV_BAD", "30m");
    expect(envNumber("TEST_ENV_BAD", 600)).toBe(600);
    expect(envNumber("TEST_ENV_BAD", 600)).toBe(600);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("rejects Infinity", () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubEnv("TEST_ENV_INF", "Infinity");
    expect(envNumber("TEST_ENV_INF", 5)).toBe(5);
  });
});

describe("siteBaseUrl", () => {
  it("strips trailing slashes and whitespace", () => {
    vi.stubEnv("SITE_BASE_URL", " https://example.com/// ");
    expect(siteBaseUrl()).toBe("https://example.com");
  });

  it("falls back to localhost when unset", () => {
    vi.stubEnv("SITE_BASE_URL", "");
    expect(siteBaseUrl()).toBe("http://localhost:3000");
  });
});

describe("cn", () => {
  it("merges conflicting Tailwind classes, last one wins", () => {
    expect(cn("p-2 text-sm", false && "hidden", "p-4")).toBe("text-sm p-4");
  });
});
