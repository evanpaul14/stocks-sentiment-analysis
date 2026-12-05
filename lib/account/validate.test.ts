import { describe, expect, it } from "vitest";
import { parseSearchQuery, parseWatchlistEntry } from "./validate";
import {
  PASSWORD_REQUIREMENTS,
  getFailedPasswordRequirements,
  isPasswordValid,
} from "@/lib/auth/passwordPolicy";
import { isSentimentLabel } from "@/lib/sentiment/labels";

describe("parseWatchlistEntry", () => {
  it("normalizes symbol case and trims whitespace", () => {
    expect(parseWatchlistEntry({ symbol: " brk-b ", companyName: "  Berkshire  " })).toEqual({
      symbol: "BRK-B",
      companyName: "Berkshire",
    });
  });

  it("drops unknown extra fields", () => {
    expect(parseWatchlistEntry({ symbol: "AAPL", companyName: "Apple", admin: true })).toEqual({
      symbol: "AAPL",
      companyName: "Apple",
    });
  });

  it.each([
    ["null", null],
    ["a string", "AAPL"],
    ["an array", ["AAPL", "Apple"]],
    ["a missing name", { symbol: "AAPL" }],
    ["a numeric symbol field", { symbol: 123, companyName: "X" }],
    ["an implausible symbol", { symbol: "AA PL", companyName: "Apple" }],
    ["an empty symbol", { symbol: "  ", companyName: "Apple" }],
    ["a blank name", { symbol: "AAPL", companyName: "   " }],
    ["an over-long name", { symbol: "AAPL", companyName: "x".repeat(201) }],
  ])("rejects %s", (_label, value) => {
    expect(parseWatchlistEntry(value)).toBeNull();
  });

  it("accepts a name at the 200-character limit", () => {
    expect(parseWatchlistEntry({ symbol: "AAPL", companyName: "x".repeat(200) })).not.toBeNull();
  });
});

describe("parseSearchQuery", () => {
  it("trims and returns the query", () => {
    expect(parseSearchQuery("  apple inc ")).toBe("apple inc");
  });

  it.each([null, undefined, 42, {}, "", "   ", "x".repeat(101)])("rejects %j", (value) => {
    expect(parseSearchQuery(value)).toBeNull();
  });

  it("accepts a query at the 100-character limit", () => {
    expect(parseSearchQuery("x".repeat(100))).toBe("x".repeat(100));
  });
});

describe("password policy", () => {
  it("accepts a password meeting every requirement", () => {
    expect(isPasswordValid("Abcdefg1!")).toBe(true);
    expect(getFailedPasswordRequirements("Abcdefg1!")).toEqual([]);
  });

  it.each([
    ["Abc1!", ["length"]],
    ["abcdefg1!", ["uppercase"]],
    ["Abcdefgh!", ["number"]],
    ["Abcdefgh1", ["special"]],
    ["", ["length", "uppercase", "number", "special"]],
  ])("reports which requirements %j fails", (password, failed) => {
    expect(getFailedPasswordRequirements(password).map((r) => r.id)).toEqual(failed);
    expect(isPasswordValid(password)).toBe(false);
  });

  it("counts a space or unicode symbol as a special character", () => {
    expect(isPasswordValid("Abcdefg1 ")).toBe(true);
    expect(isPasswordValid("Abcdefg1€")).toBe(true);
  });

  it("has a unique id per requirement", () => {
    const ids = PASSWORD_REQUIREMENTS.map((r) => r.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
});

describe("isSentimentLabel", () => {
  it("accepts exactly the three labels", () => {
    expect(["positive", "negative", "neutral"].every(isSentimentLabel)).toBe(true);
    expect(isSentimentLabel("Positive")).toBe(false);
    expect(isSentimentLabel("mixed")).toBe(false);
    expect(isSentimentLabel(undefined)).toBe(false);
  });
});
